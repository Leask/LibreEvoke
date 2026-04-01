# Tantivy Follow-up Performance Planning

Date: 2026-04-01
Branch: `codex/tantivy-followup-planning`

This plan turns the Tantivy fork analysis into a concrete performance
follow-up agenda for `psql_bm25s`.

The goal is not to imitate Tantivy's full architecture. The goal is to
identify the parts of its engineering style that are compatible with the
current `bm25s`-aligned PostgreSQL extension and sequence them into a
practical optimization program.

## Context

The Tantivy analysis suggests that its performance advantage does not come
from one isolated trick. It comes from a stack of mutually reinforcing
choices:

- specialized top-k collectors
- explicit fast-path dispatch for sort/filter/range work
- compact, mmap-friendly reader layout
- disciplined merge and maintenance paths
- block-oriented and SIMD-friendly inner loops

For `psql_bm25s`, the actionable lesson is not "become a segment engine". It
is "specialize hot execution paths more aggressively, especially around top-k,
candidate generation, and filtered ranked scans."

## Constraints

Any performance work on this branch should preserve the current project
contract:

- exact BM25 semantics remain the default
- `psql_bm25s_search_*_result(...)` remains the canonical exact API
- PostgreSQL integration remains explicit; no planner-magic semantic drift
- the project remains `bm25s`-aligned rather than evolving into a new search
  engine architecture

## Current Hotspots Worth Following Up

### 1. Heap-based top-k is still the default core primitive

Relevant code:

- [`src/psql_bm25s_core.c`](src/psql_bm25s_core.c)
  - `psql_bm25s_topk(...)`
  - `psql_bm25s_topk_subset(...)`

Current shape:

- both paths use a bounded min-heap
- final output is sorted via `qsort(...)`
- the logic is simple and correct, but it is more generic than Tantivy's
  dedicated `TopNComputer` style path

Why this matters:

- top-k is the dominant retrieval shape in the current benchmark story
- improvements here benefit both SQL-facing ranking and explicit result APIs

Follow-up idea:

- prototype a `TopN` path that buffers up to `2k` or `4k` candidates and
  truncates with a partition/select strategy instead of maintaining a strict
  heap on every candidate
- keep the current heap path as the fallback / correctness baseline

Expected win:

- lower comparator and sift cost on large candidate sets
- less overhead in ordered and filtered ranking paths that already know `k`

Risk:

- easy to regress tie-breaking if not carefully matched to current semantics

### 2. Sparse candidate gathering and ranking are still two-step

Relevant code:

- [`src/psql_bm25s_am.c`](src/psql_bm25s_am.c)
  - `psql_bm25s_am_prepare_search_state_sparse(...)`
  - `psql_bm25s_am_collect_candidate_ids_from_query_ids(...)`
  - `psql_bm25s_am_collect_query_candidate_ids(...)`
  - `psql_bm25s_am_rank_candidate_ids(...)`

Current shape:

- gather candidates into `touched_doc_ids`
- accumulate into `score_workspace`
- run `psql_bm25s_topk_subset(...)` after accumulation

Why this matters:

- this already resembles a block-friendly sparse path
- but it still performs candidate collection and ranking as separate phases

Follow-up idea:

- add a bounded top-k accumulator that can operate directly on the touched set
  without always materializing a second full candidate ranking phase
- evaluate whether candidate gathering can maintain a threshold while scoring,
  especially for filtered ordered scans

Expected win:

- less post-processing on sparse/high-selectivity queries
- lower memory movement on filtered ordered scan paths

Risk:

- the visibility fallback logic currently expands when not enough visible hits
  are found; any thresholded path must preserve this exact behavior

### 3. Non-sparse filtered scans still fall back to full score vectors

Relevant code:

- [`src/psql_bm25s_am.c`](src/psql_bm25s_am.c)
  - filtered / boolean ranked scan paths around the existing
    `psql_bm25s_scores_from_ids(...)` calls
- [`src/psql_bm25s_core.c`](src/psql_bm25s_core.c)
  - `psql_bm25s_scores_from_ids(...)`
  - `psql_bm25s_scores_from_tokens(...)`

Current shape:

- when the sparse fast path does not apply, some scan shapes still compute a
  full score vector and then prune/rank candidates afterward

Why this matters:

- Tantivy wins repeatedly by switching to a more specialized execution path
  when query and field shape allow it
- our current fallback is exact, but it is often broader than necessary

Follow-up idea:

- add candidate-restricted scoring kernels that take a candidate doc list
  directly
- separate "score all docs" from "score this candidate set" as explicit core
  primitives

Expected win:

- lower cost on boolean / filtered paths where candidate sets are much smaller
  than the full corpus

Risk:

- a candidate-restricted scorer must remain semantically identical to the
  full-vector path for the candidate subset

### 4. Ordered and filtered ordered scans deserve more specialization

Relevant code:

- [`src/psql_bm25s_am.c`](src/psql_bm25s_am.c)
  - `psql_bm25s_am_scan_init_query_match_ordered(...)`
  - ordered scan initialization and candidate ranking helpers

Current shape:

- ordered scans are now supported and correct
- filtered ordered scans already use candidate collection and subset ranking
- phrase / grouped / verified-query variants add more work on top

Why this matters:

- this is the most Tantivy-like opportunity in the current PostgreSQL-facing
  design
- it is exactly where collector specialization should pay off

Follow-up idea:

- split ordered scan paths into clearer hot classes:
  - simple ranked ordered scan
  - filtered ordered scan
  - verified/phrase/grouped ordered scan
- avoid paying verification or expansion costs until the cheap path has been
  exhausted

Expected win:

- better top-k latency on SQL-native ranking paths
- clearer explainability about which fast path was chosen

Risk:

- ordered scan code is already integration-heavy; structural changes should be
  incremental

### 5. Query preparation and reusable query state should be expanded

Relevant code:

- [`src/psql_bm25s_am.c`](src/psql_bm25s_am.c)
  - prepared-query parsing
  - token-id mapping helpers

Current shape:

- prepared and index-bound query support already exists in pieces
- but repeated query planning, token-id lookup, and verified-query setup still
  leave room for specialization

Why this matters:

- Tantivy benefits from clear query objects and field-aware dispatch
- query preparation is a low-risk way to cut repeated setup cost without
  changing the storage model

Follow-up idea:

- formalize more reusable prepared query objects for:
  - token-id mapped ranked queries
  - grouped / boolean plans
  - ordered scan reuse

Expected win:

- lower repeated query setup cost
- cleaner internal API layering

Risk:

- caching must stay index-bound and version-safe

### 6. Reader/cache load and overlay rebuild costs need their own profiling

Relevant code:

- [`src/psql_bm25s_am.c`](src/psql_bm25s_am.c)
  - cache entry load
  - `sorted_vocab`
  - `score_workspace`
  - overlay construction
- [`src/psql_bm25s_storage.c`](src/psql_bm25s_storage.c)

Current shape:

- the current system does exact work correctly
- but its load path, cache path, and overlay path are not yet optimized with
  the same intensity as the ranking hot path

Why this matters:

- Tantivy's architecture emphasizes that layout and load cost are part of the
  search-performance story
- our mutable overlay path is exact but can be expensive by design

Follow-up idea:

- profile and separate:
  - cache-entry load cost
  - vocab / token-id lookup cost
  - overlay reconstruction cost
  - ranking cost after load
- then decide where compactness or lighter-weight auxiliary structures would
  pay off

Expected win:

- better understanding of cold vs warm search cost
- lower scan-start overhead for repeated workloads

Risk:

- easy to spend time here before the main top-k and candidate-path wins are
  harvested

### 7. SIMD work should be explicit and benchmark-targeted, not assumed

Relevant code:

- [`src/psql_bm25s_core.c`](src/psql_bm25s_core.c)
  - score accumulation
  - optional `weight_mask`
  - nonoccurrence handling

Current shape:

- there are obvious SIMD-looking opportunities in score accumulation and
  post-processing
- but past evidence already showed that some low-level SIMD work can miss the
  real benchmark hot path if the query shape does not exercise it

Why this matters:

- Tantivy benefits from SIMD because it already has block-oriented layouts and
  specialized paths
- we should not optimize low-level loops before confirming they dominate the
  wall time

Follow-up idea:

- only attempt SIMD after the exact hot path is identified with targeted
  profiling
- prioritize kernels that matter for the current authoritative matrix:
  - `lucene`
  - `ids`
  - `text[]`
  - no `weight_mask`

Expected win:

- better odds that a low-level optimization actually moves the benchmark

Risk:

- high implementation effort with little observable gain if the wrong kernel is
  chosen

## Priority Order

### Priority 1: Immediate, likely high-value

1. top-k collector redesign for `psql_bm25s_topk(...)` and
   `psql_bm25s_topk_subset(...)`
2. candidate-gathering plus ranking tightening on sparse paths
3. candidate-restricted scoring kernels for filtered / boolean scans

### Priority 2: Important, but after the hot path is clearer

4. ordered-scan class specialization
5. expanded prepared-query and reusable query-state support
6. load-path and overlay-path profiling and trimming

### Priority 3: Only after targeted profiling

7. SIMD work on confirmed benchmark-dominant kernels

## Things We Should Explicitly Not Do

These are tempting, but should not be the default direction for this branch:

- do not rebuild `psql_bm25s` around immutable segment architecture
- do not import a full Tantivy-style docstore / fast-field subsystem
- do not let planner-dependent magic become the main SQL contract
- do not chase BM25L / BM25+ / `weight_mask` micro-optimizations before the
  `lucene` benchmark path is better covered

## Validation Plan

Each optimization stage should be validated in three layers:

1. correctness
   - existing tests must continue to pass
   - tie-breaking and exact top-k behavior must remain unchanged

2. focused micro / path-specific measurement
   - top-k microbench
   - sparse candidate ranking microbench
   - filtered ordered scan benchmark

3. representative end-to-end confirmation
   - rerun a small smoke set first
   - only then rerun selected larger benchmark points

The full `15 x 5` authority matrix should be rerun only after a branch shows a
clear signal in focused tests.

## Immediate Next Tasks On This Branch

1. Add a focused microbenchmark for `psql_bm25s_topk(...)` and
   `psql_bm25s_topk_subset(...)`.
2. Prototype a buffered / selection-based top-k implementation behind a
   compile-time or local switch.
3. Add a candidate-restricted scorer API in the core.
4. Rewire one filtered ordered-scan path to use the new primitives.
5. Benchmark the prototype on a small controlled matrix before touching the
   full performance suite.
