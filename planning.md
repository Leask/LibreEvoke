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

## Progress So Far

### Confirmed wins already landed

These optimizations are committed and kept on this branch:

1. `d80d2b6` `Optimize sorted top-k collection path`
   - buffered collector for sorted top-k
   - positive signal on `scifact`, `fiqa`, and stronger on `quora`

2. `43b0a68` `Optimize candidate-restricted filtered ordering`
   - improved filtered ordered query path
   - measured gains:
     - `fiqa`: `+11.21%`
     - `quora`: `+147.54%`

3. `667d536` `Optimize full ranking of candidate subsets`
   - direct full ranking when a candidate subset must be returned in order
   - measured gains:
     - `fiqa` filtered ordered must+should: `+12.85%`
     - `quora` filtered ordered must+should: `+2.78%`
   - neutral on a broader mid-candidate case:
     - `quora`: `-0.11%`

4. single-MUST candidate-set fast path
   - for `must_clause_count == 1` and no `MUST_NOT`, build the
     candidate set directly from the MUST clause instead of collecting
     the union of all positive clauses and filtering it back down
   - measured gains with the focused query-only harness:
     - `fiqa`: `+14.58%`
     - `quora`: `+66.34%`
   - build-time movement in the harness was noise-level to small and is
     not the optimization target here

5. skip `SHOULD` clauses when `MUST` clauses are present during
   candidate-set construction
   - once a query has one or more `MUST` clauses, `SHOULD` terms do not
     affect candidate membership; they only affect ranking
   - measured with a local `2 MUST + 1 SHOULD` query-only harness:
     - `fiqa`: `+42.84%`
     - `quora`: `+2.92%`
   - build-time movement stayed within about `+1%`

6. single-MUST plus `MUST_NOT` candidate-set fast path
   - for `must_clause_count == 1` and one or more `MUST_NOT` clauses,
     build the candidate set directly from the MUST clause, then subtract
     excluded docs in-place instead of allocating an index-sized exclusion
     bitmap for the full corpus
   - measured with a local `1 MUST + 1 SHOULD + 1 MUST_NOT` query-only
     harness:
     - `fiqa`: `+56.92%`
     - `quora`: `+36.64%`
   - build-time movement in the harness was small and not the target

7. two-MUST candidate intersection fast path
   - for exactly two `MUST` clauses and no `MUST_NOT`, build the
     candidate set from the narrower clause and intersect directly with the
     second clause, instead of using generic must-count bookkeeping across
     the union of all touched docs
   - measured with a local `2 MUST + 1 SHOULD` query-only harness:
     - `fiqa`: `+18.24%`
     - `quora`: `+124.05%`
   - build-time movement stayed within noise (`+0.65%` and `-4.03%`)

8. `3+ MUST` candidate intersection fast path
   - for three or more `MUST` clauses and no `MUST_NOT`, sort MUST clauses
     by posting span, seed from the narrowest clause, then intersect the
     candidate set in place with each remaining MUST clause
   - measured with a local `3 MUST + 1 SHOULD` query-only harness:
     - `fiqa`: `+2.49%`
     - `quora`: `+210.80%`
   - build-time movement was small but positive (`+7.11%` and `+7.18%`)

9. conjunction-only boolean-AST raw-query candidate planning
   - for raw boolean queries shaped as conjunctions of positive terms plus
     optional negations, build an exact `MUST` / `MUST_NOT` candidate plan
     from the AST and reuse the existing candidate collector before verified
     ranking
   - this lets raw `A AND B` / `A AND B AND NOT C` queries benefit from the
     previously landed MUST-intersection fast paths instead of falling back
     to the union of all positive terms
   - measured with a warmed verified raw-query harness:
     - `fiqa`: `+309.51%`
     - `quora`: `+118.78%`
   - `installcheck` passed after this change

10. conjunctions with positive or negated `OR` subclauses in raw queries
    - extended boolean-AST candidate planning so conjunction-only raw queries
      can also treat `OR` subtrees as exact clause-level unions, including
      negated `OR` groups such as `A AND NOT (B OR C)`
    - this keeps the same exact candidate-planning idea but broadens the
      supported raw-query shapes from plain `A AND B` to `A AND (B OR C)` and
      `A AND NOT (B OR C)`
    - measured with a warmed raw boolean harness:
      - `fiqa`: `+252.91%`
      - `quora`: `+358.15%`
    - `installcheck` passed after this change

11. positive boolean-AST recursive candidate planning
    - for raw boolean queries without negation, recursively build candidate
      sets from the AST itself:
      - `TERM` => posting-derived candidate set
      - `AND` => intersection
      - `OR` => union
    - this catches shapes that the conjunction-only planner still missed, such
      as `A OR (B AND C)`, and avoids falling back to the union of all
      positive terms before verification
    - measured with a warmed raw boolean harness:
      - `fiqa`: `+33.34%`
      - `quora`: `+17.07%`
    - existing integration coverage for `cat OR bird AND missing` still
      passed under `installcheck`

12. legacy raw phrase candidate pruning
    - raw phrase queries previously fed the verified path with the full
      `plan->positive_ids` union, even when a quoted phrase could be seeded
      from a much narrower intersection of its component token postings
    - for legacy raw phrase queries, collect candidate docs phrase-by-phrase:
      - single term / prefix terms still use the normal candidate collector
      - multi-token phrases sort their token ids by posting span, seed from
        the rarest token, then intersect the remaining phrase tokens
      - `MUST` phrase/term clauses intersect; in all-`SHOULD` queries they
        union; `MUST_NOT` remains verification-only
    - measured with a local warmed raw phrase harness:
      - `scifact`: `+1064.79%`
      - `scidocs`: `+1382.10%`
    - on larger local phrase harnesses, the pre-change baseline repeatedly
      failed in the raw verified phrase path (`invalid psql_bm25s index
      metapage` / `truncated psql_bm25s index payload`), while the narrowed
      candidate path completed on `arguana`, `fiqa`, and `quora`
    - `installcheck` still passed after this change

13. phrase candidate pruning for `@@` and filtered ordered scans
    - the same broad positive-union issue also existed in the operator scan
      paths:
      - `tokens @@ '"foo bar"'`
      - `WHERE tokens @@ ... ORDER BY tokens <=> ...`
    - for non-AST phrase queries, these scan initializers now reuse the same
      narrower phrase candidate collector instead of the generic query-plan
      candidate collector
    - local phrase-scan harnesses on the pre-change baseline repeatedly
      failed in the phrase operator path (`invalid psql_bm25s index metapage`
      / `truncated psql_bm25s index payload`)
    - the narrowed candidate path completed successfully on representative
      medium datasets:
      - `fiqa`: `3196.47 qps`
      - `quora`: `2622.82 qps`
    - because the baseline path was not stable enough to finish the same
      harness, this one should be read as a keep-on-correctness-and-viability
      win first, with a strong performance signal second
    - `installcheck` still passed after this change

14. phrase-aware positive boolean-AST candidate planning
    - positive boolean-AST planning was still broadening phrase terms too
      early:
      - `TERM` nodes inside shapes like `"foo bar" OR (baz AND qux)` were
        using the generic posting-union collector instead of the narrower
        phrase-token intersection collector
    - the recursive positive-AST planner now reuses the phrase-aware term
      collector for `TERM` nodes, so phrase terms inside positive ASTs keep
      the same narrow seed they already use in the legacy raw-phrase path
    - measured with a local warmed raw phrase-AST harness using identical
      generated cases in baseline and candidate runs:
      - `fiqa`: `+819.40%`
      - `quora`: `+768.76%`
    - candidate-set bounds were unchanged across baseline and candidate:
      - `fiqa`: median bound `3506`, max bound `13789`
      - `quora`: median bound `5651`, max bound `129451`
    - added an integration regression for:
      - `"cat bird" OR (cat AND feline)`
    - `installcheck` still passed after this change

15. phrase-aware boolean-AST candidate planning for `@@` and
    `@@ + <=>` scans
    - the operator scan initializers still had their own broad boolean-AST
      path:
      - collect all positive term ids
      - union their posting lists
      - then verify the grouped / phrase predicate afterwards
    - that meant `WHERE tokens @@ '"foo bar" OR (baz AND qux)'` and the
      filtered ordered variant were still missing the narrower phrase-aware
      positive-AST collector used by raw query search state
    - both operator paths now:
      - try `psql_bm25s_am_collect_positive_boolean_ast_candidate_ids(...)`
      - fall back to the old positive-term union only when the AST shape is
        unsupported, such as negation
    - measured with a local warmed phrase-AST scan harness:
      - `fiqa`: `+937.87%`
      - `quora`: `+970.79%`
    - candidate-set bounds matched between baseline and candidate:
      - `fiqa`: median bound `3506`, max bound `13789`
      - `quora`: median bound `5651`, max bound `129451`
    - added integration regressions for:
      - `tokens @@ '"cat bird" OR (cat AND feline)'`
      - `WHERE ... ORDER BY tokens <=> ARRAY['cat','bird','feline']`
    - `installcheck` still passed after this change

16. direct `text[]` verification for phrase and verified query paths
    - the remaining hot path after candidate narrowing was no longer broad
      candidate planning; it was verification itself:
      - fetch heap tuple
      - detoast / deconstruct `text[]`
      - materialize `char **`
      - walk the decoded token strings again in
        `psql_bm25s_am_doc_matches_query(...)`
    - the verified-hit collector and phrase-candidate verifier now skip the
      intermediate `char **` conversion and match directly against `text[]`
      array elements:
      - `collect_verified_hits(...)`
      - `filter_phrase_candidate_ids(...)`
    - this keeps the same exact semantics while cutting a full token-copy /
      CString materialization step out of the hot verification loop
    - measured with warmed local phrase/phrase-AST harnesses against the
      previous committed baseline:
      - `quora` phrase-AST operator scan: `+16.34%`
      - `quora` raw phrase-AST query: `+11.93%`
      - `fiqa` raw phrase-AST query: `+13.12%`
      - `fiqa` phrase-AST operator scan: `+44.33%`
    - `installcheck` still passed after this change

17. precomputed query token lengths in normalized verification paths
    - after moving phrase / verified checks onto direct `text[]` matching,
      the next repeated cost was still visible inside the hot comparison
      loop:
      - `strlen(term->tokens[j])`
      - repeated across prefix matching and direct array verification
    - query terms now carry `token_lens` alongside `tokens`, and the
      normalization path keeps both arrays in sync after token filtering /
      shrinking
    - this removes repeated string-length work from the verifier and also
      fixes a correctness hole where normalized tokens could otherwise leave
      stale cached lengths behind
    - measured with warmed local phrase/phrase-AST harnesses against
      `1956c3f` (the previous committed verifier baseline):
      - `fiqa` raw phrase-AST query: `+4.17%`
      - `quora` raw phrase-AST query: `+5.58%`
      - `fiqa` phrase-AST operator scan: `+3.12%`
      - `quora` phrase-AST operator scan: `+12.81%`
    - `installcheck` still passed after this change

### Experiments completed and rejected

These were tried locally and reverted because the signal was not good enough:

1. Reusing clause workspaces inside
   `collect_query_candidate_ids()`
   - regressed due to reset/cleanup overhead dominating the saved allocation
   - observed regressions included:
     - `fiqa` ordered must: `-1.57%`
     - `quora` ordered must: `-10.34%`
     - `quora` filtered must path: `-24.53%`

2. Direct full-sort path for
   `psql_bm25s_topk(sorted && k == num_scores)`
   - negative on the pure ordered full-scan harness
   - observed:
     - `fiqa`: `-1.28%`
     - `scidocs`: `-5.79%`

3. Candidate-restricted positive-only sparse scorer for
   filtered query search state
   - mixed to negative
   - observed:
     - `fiqa`: `-7.67%`
     - `quora`: `+0.63%`

4. Small stack-buffer optimization for short query-id filtering
   - signal too weak and inconsistent
   - observed:
     - `fiqa ids`: `-1.96%`
     - `fiqa text[]`: `+1.63%`
     - `quora ids`: `+0.16%`
     - `quora text[]`: `-1.05%`

5. Sparse reusable workspaces for
   `psql_bm25s_am_collect_query_candidate_ids()`
   - motivated by query-only profiling that exposed candidate collection as a
     backend hotspot
   - first cache-entry-based version regressed clearly in query-only A/B
   - observed:
     - `fiqa`: `-11.97%`
     - `quora`: `-13.19%`
   - conclusion:
     - do not keep this version
     - if revisited, it needs a different gather/reset shape, not just cached
       copies of the current arrays

6. Small-`k` insertion-sort replacement for final top-k ordering
   - motivated by query-only profiling that still showed `qsort` inside
     `psql_bm25s_topk_subset(...)`
   - first version was mixed and too weak to keep
   - observed:
     - `fiqa`: `-6.39%`
     - `quora`: `+2.25%`
   - conclusion:
   - not stable enough to keep as-is
   - if revisited, it likely needs a more specialized tiny-`k` path than a
     generic insertion sort

7. two-MUST plus `MUST_NOT` extension of the direct intersection path
   - extended the two-MUST fast path to subtract `MUST_NOT` hits in the same
     specialization
   - mixed signal on query-only A/B
   - observed:
     - `fiqa`: `-3.10%`
     - `quora`: `+36.17%`
   - conclusion:
     - too unstable to keep as-is
     - leave the two-MUST fast path in place, but do not broaden it to
       `MUST_NOT` without a cleaner discriminating rule

8. oversampled initial ranking for verified / phrase queries
   - tried taking an initial `4x k` ranked slice before verification to
     reduce fallback reranking
   - cold and warmed query-only A/B both stayed negative enough to reject
   - warmed observed regressions:
     - `fiqa`: `-2.85%`
     - `quora`: `-2.20%`

9. packed single-allocation token decoding for `text[]`
   - replaced per-token `TextDatumGetCString` / `pfree` with a contiguous
     pointer-plus-bytes allocation for decoded token arrays
   - still regressed the verified raw-query harness badly enough to reject
   - observed regressions:
     - `fiqa`: `-44.71%`
     - `quora`: `-61.73%`

10. simple two-term boolean-AND verifier fast path
    - tried a one-pass verifier for `TERM AND TERM` boolean-AST queries
      during heap-token verification
    - signal stayed negative on warmed runs, so it was reverted
    - observed regressions:
      - `fiqa`: `-2.85%`
      - `quora`: `-2.20%`

11. recursive mixed-negation boolean-AST candidate planning
    - tried to generalize raw boolean candidate planning to shapes like
      `A OR (B AND NOT C)` by recursively combining:
      - `OR` => union
      - `AND` => intersection
      - `NOT` children under `AND` => subtraction
    - signal was not stable enough to keep
    - observed:
      - `fiqa`: `+4.14%`
      - `quora`: `-16.19%`
    - conclusion:
      - reject this broader recursive variant
      - the boolean-AST line looks close to exhausted; the remaining wins
        came from narrower exact candidate-plan specializations

12. precomputed term-match evaluation for boolean-AST verification
    - tried replacing repeated per-node term / phrase rescans during
      verification with:
      - one `mark_query_term_matches(...)` pass per doc
      - then boolean-AST evaluation over a precomputed `term_matches[]`
        array
    - motivated by phrase-AST scan profiling that showed
      `filter_phrase_candidate_ids()` dominating backend time after candidate
      planning had already been narrowed
    - incremental A/B against the already-optimized baseline (`f596708`)
      stayed negative:
      - phrase-AST operator scan on `quora`: `-6.72%`
      - raw phrase-AST query on `quora`: `-0.45%`
    - conclusion:
      - reject this implementation
      - the extra per-doc boolean-AST bookkeeping did not beat the existing
        recursive verifier on the warmed medium-scale harness

13. heap-TID ordering before phrase candidate verification
    - tried sorting large phrase candidate sets by heap TID before
      `filter_phrase_candidate_ids()` fetched tokens, to see whether better
      heap locality would beat the extra sort cost
    - measured on the warmed `quora` phrase-AST operator harness against the
      already-optimized baseline (`f596708`)
    - observed regression:
      - `quora`: `-9.41%`
    - conclusion:
    - reject this implementation
    - the added `qsort` and copied candidate array cost more than the heap
        locality gained on the representative medium-scale phrase scan

14. lazy phrase / grouped verification for operator scans
    - profile-guided follow-up after the phrase-AST candidate-planning wins
      showed that operator `@@` and `@@ + <=>` scans were still paying a large
      eager verification bill in:
      - `psql_bm25s_am_scan_init_query_match(...)`
      - `psql_bm25s_am_scan_init_query_match_ordered(...)`
    - the old path collected a broad candidate set and then immediately fetched
      heap rows and verified every candidate before the scan could return the
      first hit
    - new path:
      - keeps the broad candidate/ranked set
      - stores the parsed query and indexed attnum in scan state
      - verifies candidates lazily in `psql_bm25s_am_scan_next_hit(...)`
        right before returning a visible tuple
    - warmed A/B against the committed baseline (`12f56dc`)
      on the phrase-AST operator harness:
      - `quora`: `+151.30%`
      - `fiqa`: `+603.86%`
    - conclusion:
      - keep this implementation
      - the real problem was not phrase planning anymore; it was paying full
        heap fetch / detoast / verification cost during scan initialization
      - after this fix, the next likely wins are deeper in document fetch and
        phrase verification itself, not in another round of broad planner
        specialization

### Current conclusion

The first three committed wins are real enough to keep. The next batch of
micro-optimizations did not produce stable enough wins to justify more code
complexity.

The newest candidate-collection fast paths are also strong enough to keep.
They confirm that the most useful next work is still narrow specialization of
candidate planning and verification entry shapes, not generic parse/cache
layers.

The newest phrase-AST work continues that pattern:

- phrase-aware candidate planning for raw queries and operator scans produced
  very large wins
- the next two follow-up attempts at the verification layer
  (`term_matches[]` precompute and heap-TID reordering) both regressed

That suggests the branch has now fixed two distinct classes of mistakes:

- overly broad candidate planning for boolean / phrase query shapes
- eager verification inside operator scan initialization

After those were corrected, the remaining bottlenecks look more like heap row
fetch, detoast, and per-document phrase verification cost than planner shape
mistakes.

That changes the next loop:

- stop guessing small collector/scorer tweaks
- profile real backend time on representative query shapes after lazy operator
  verification
- use the profile to rank the next storage / fetch / verification targets

### Profiling-first tooling now in place

This branch now has:

1. [`scripts/profile_pg_backend.py`](scripts/profile_pg_backend.py)
   - launches a benchmark command
   - waits for a PostgreSQL backend by exact `application_name`
   - captures a macOS `sample` profile

2. [`scripts/benchmark_filtered_ordered_must_query_only.py`](scripts/benchmark_filtered_ordered_must_query_only.py)
   - prepares a dataset-specific benchmark database once
   - writes a reusable state file
   - can later run a pure query loop without redoing build/COPY work

3. [`scripts/run_perf_iteration.py`](scripts/run_perf_iteration.py)
   - builds and installs a baseline ref and the current candidate worktree
   - runs the focused harness for one or more datasets
   - writes per-label JSON artifacts plus a comparison report
   - emits an automatic `keep` / `reject` / `inconclusive`
     recommendation based on median QPS delta and worst-case regression

This is the preferred path for future backend profiling, because earlier
samples were still dominated by build and COPY work.

### Automation loop for future iterations

The intended loop on this branch is now:

1. make one candidate code change
2. run `scripts/run_perf_iteration.py` against a focused dataset set
3. inspect:
   - `comparison.json`
   - `comparison.md`
   - per-label raw JSON artifacts
4. keep or revert based on the reported signal
5. move to the next idea only after the previous one is explicitly
   accepted or rejected

Example:

```bash
python3 scripts/run_perf_iteration.py \
    --datasets fiqa quora \
    --output-dir /Volumes/Betty/Tmp/tantivy_followup_local/iteration_01
```

### Query-only profile findings

On `fiqa` filtered ordered must-query runs, the clean backend sample points to
three real cost centers:

1. `psql_bm25s_topk_subset(...)`
   - repeated final descending sorts still show up clearly

2. `psql_bm25s_am_collect_query_candidate_ids(...)`
   - candidate gathering remains visible once build noise is removed

3. `psql_bm25s_am_query_token_ids_cached(...)`
   - repeated `bsearch/strcmp` token-id lookup is now visible enough to merit
     direct profiling

## Current Hotspots Worth Following Up

### 1. Heap-based top-k and final ordering are still hot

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
- query-only sampling still shows visible time in final ordering for candidate
  subsets

Follow-up idea:

- prototype a `TopN` path that buffers up to `2k` or `4k` candidates and
  truncates with a partition/select strategy instead of maintaining a strict
  heap on every candidate
- keep the current heap path as the fallback / correctness baseline
- prefer full-path specialization over generic small-sort substitutions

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
- if reusable workspaces are revisited, pair them with touched-doc-only reset
  or a different gather algorithm; do not just cache the current arrays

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

1. Build a repeatable backend profiling loop for local query shapes:
   - filtered must
   - filtered ordered must
   - ordered full
   - plain `search_*_result(...)`
2. Capture backend stack samples with a stable `application_name`.
3. Identify whether the next real hotspot is:
   - score accumulation
   - candidate collection
   - visibility filtering
   - query token-id mapping
   - result materialization
4. Only then pick the next code change.

## Exploration Log

### 2026-04-01: query-only profiling helpers and failed follow-up lines

Added local-only helpers:

- `scripts/profile_pg_backend.py`
- `scripts/benchmark_filtered_ordered_must_query_only.py`

These let us separate query-time work from:

- dataset tokenization
- `COPY`
- index build

The first clean `fiqa` filtered-ordered must-query sample confirmed the main
query-time hotspots after the earlier top-k work were still:

- `psql_bm25s_topk_subset(...)`
- `psql_bm25s_am_collect_query_candidate_ids(...)`
- `psql_bm25s_am_query_token_ids_cached(...)`

#### 2026-04-01: sparse reusable workspace for candidate collection

Tried:

- reusing clause-level workspaces inside
  `psql_bm25s_am_collect_query_candidate_ids()`

Result:

- regressed on query-only A/B
  - `fiqa`: `-11.97%`
  - `quora`: `-13.19%`

Why it failed:

- the attempted reuse path turned local sparse work into broader array reset
  work
- the old path benefits from touching relatively little state
- the revised path paid memory-bandwidth cost that the query did not need

Decision:

- rejected
- do not revisit unless the reset strategy itself becomes sparse

#### 2026-04-01: exact vocab hash for `query_token_ids_cached()`

Tried:

- building an exact token hash table per cached index entry
- using it in `psql_bm25s_am_query_token_ids_cached()` instead of repeated
  `bsearch`

Result:

- strongly negative on query-only A/B
  - `fiqa`: `-59.91%`
  - `quora`: `-37.84%`

Observed shape:

- median latency barely moved
- total runtime jumped

Interpretation:

- the dominant cost was building the full exact-vocab hash for the backend
- that one-time startup cost dominated the measured query loop
- the per-query lookup savings were too small to pay back the build cost on the
  tested workloads

Decision:

- rejected
- do not rebuild per-entry full exact-token maps unless a much cheaper
  construction strategy appears

#### 2026-04-01: backend-local parsed-query cache

Tried:

- a backend-local parsed-query cache keyed by:
  - index oid
  - query text
  - lowercase / stemming / diacritic flags
- cache only for the no-stopwords path

Result:

- also negative on query-only A/B
  - `fiqa`: `-62.57%`
  - `quora`: `-44.73%`

Interpretation:

- for the current filtered ordered must-query benchmark, query parsing is not
  dominant enough
- cache management plus lookup overhead outweighed the saved parse work
- a simple linear cache is not the right tradeoff here

Decision:

- rejected
- prepared-query reuse remains interesting, but only as a more targeted design,
  not as a broad per-backend parsed-query cache

### Updated immediate direction

The last two lines that looked promising from the profile did not convert into
wins:

- token-id lookup acceleration by per-entry exact vocab hash
- broad parsed-query caching

That narrows the next real direction to:

1. more profiling on candidate gathering / ranking itself
2. only then a narrower specialization in:
   - candidate-restricted ranking
   - visibility filtering
   - result materialization

In short:

- keep the earlier committed wins
- stop chasing generic query parse / token-id caches for now
- return to profiling-first on the actual ranking path

### 2026-04-01: refreshed query-only profile on committed code

After reverting the failed `exact vocab hash` and `parsed-query cache`
experiments, we reran a clean query-only backend sample on:

- `quora`
- filtered ordered must-query path
- current committed branch state only

Artifacts:

- `/Volumes/Betty/Tmp/tantivy_followup_local/profile_round2_quora`

The sample again pointed mostly at:

- `psql_bm25s_am_collect_query_candidate_ids(...)`

with only minor visible time in:

- `psql_bm25s_am_scan_next_hit(...)`
- visibility checking

This matters because it confirms:

- the next useful optimization is still most likely inside candidate gathering
- not in broad query parsing caches
- not in full-vocab exact token lookup structures

Updated next-step rule:

- do not spend more time on generic per-backend query parse caches
- do not spend more time on full exact-vocab auxiliary maps
- focus the next iteration directly on candidate collection, ideally with a
  narrower, profile-driven specialization

### 2026-04-01: single-MUST plus MUST_NOT fast path

Tried:

- a new specialization in
  `psql_bm25s_am_collect_query_candidate_ids()`
- shape:
  - one `MUST`
  - one or more `MUST_NOT`
  - optional `SHOULD`
- strategy:
  - collect candidates directly from the single MUST clause
  - mark only those candidate docs in the reusable candidate workspace
  - scan `MUST_NOT` postings against the candidate set only
  - compact the candidate array in place

Result:

- strong positive signal on query-only A/B
  - `fiqa`: `+56.92%`
  - `quora`: `+36.64%`

Interpretation:

- this query shape still paid too much for generic full-corpus exclusion
  handling
- once the exact candidate set is known to come from one MUST clause, the
  remaining work can stay constrained to that candidate set
- this is another confirmation that narrow candidate-collection
  specializations are the most productive path on this branch

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: fast path single exact term/phrase query planning

Tried:

- after the phrase candidate and verification wins, a longer local profile of
  the current best phrase-scan path showed the next hotspot had moved into
  `psql_bm25s_am_scan_init()`, especially:
  - `psql_bm25s_am_build_query_plan(...)`
  - `psql_bm25s_am_expand_query_term_ids(...)`
- the common raw/operator phrase shape was still paying the fully generic
  plan-building path even when the parsed query was just one exact term or one
  exact quoted phrase
- added a narrow fast path for:
  - non-boolean raw queries
  - `query->len == 1`
  - exact `TERM` or exact `PHRASE` (not prefix)
- the fast path:
  - does exact vocab lookup into one fixed-size allocation
  - skips the generic grow/realloc loop in
    `psql_bm25s_am_expand_query_term_ids(...)`
  - aliases `plan.positive_ids` to the single clause token-id buffer instead
    of doing a second positive-id append/copy

Result:

- positive on all four local A/B points:
  - raw phrase query harness:
    - `fiqa`: `+5.30%`
    - `quora`: `+1.23%`
  - filtered ordered phrase-scan harness:
    - `fiqa`: `+6.33%`
    - `quora`: `+15.77%`

Interpretation:

- once the larger candidate-planning costs were removed, the next waste on
  short exact raw phrase shapes was generic query-plan construction itself
- this path does not change any retrieval logic; it only avoids repeated
  allocation/growth/copy work for the one-clause exact term/phrase case
- the effect is modest on raw phrase queries, but clearer on the ordered
  phrase scan path because scan init is a larger fraction of end-to-end cost

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: two-MUST plus MUST_NOT extension

Tried:

- extending the exact two-MUST intersection fast path to also subtract
  `MUST_NOT` postings in the same specialization

Result:

- mixed signal on query-only A/B
  - `fiqa`: `-3.10%`
  - `quora`: `+36.17%`

Interpretation:

- the extra subtraction work can pay off on some larger cases
- but the broader specialization does not have a stable enough shape to beat
  the generic path consistently
- the current guard is too coarse

Decision:

- rejected for now
- keep the narrower two-MUST fast path only

### 2026-04-01: two-MUST intersection fast path

Tried:

- a new specialization in
  `psql_bm25s_am_collect_query_candidate_ids()`
- shape:
  - exactly two `MUST` clauses
  - no `MUST_NOT`
  - optional `SHOULD`
- strategy:
  - estimate each MUST clause's posting span
  - seed from the narrower MUST clause
  - mark its candidate docs
  - scan the second MUST clause and keep only the exact intersection

Result:

- strong positive signal on query-only A/B
  - `fiqa`: `+18.24%`
  - `quora`: `+124.05%`

Interpretation:

- the generic must-count path still does too much work for the exact
  two-clause intersection case
- once the query shape narrows to two MUST clauses, explicit intersection is
  cheaper than union-plus-count bookkeeping
- this extends the same pattern seen in the single-MUST and single-MUST plus
  `MUST_NOT` specializations

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: `3+ MUST` intersection fast path

Tried:

- a generalized candidate-collection specialization for:
  - three or more `MUST` clauses
  - no `MUST_NOT`
  - optional `SHOULD`
- strategy:
  - estimate each MUST clause's posting span
  - sort MUST clauses from narrowest to widest
  - seed from the narrowest MUST clause
  - intersect candidate ids in place with each remaining MUST clause

Result:

- positive on both query-only A/B datasets
  - `fiqa`: `+2.49%`
  - `quora`: `+210.80%`

Interpretation:

- the same structural lesson still holds once the query has more than two
  MUST clauses
- the generic must-count path keeps paying for union-style bookkeeping when
  the exact candidate set is really an ordered intersection
- the gain is modest on `fiqa` but very large on `quora`, which is enough to
  keep the specialization

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: filtered raw-query path reuses candidate collector

Tried:

- rewired `psql_bm25s_am_prepare_filtered_query_search_state()` to stop
  rebuilding `must_counts` / `excluded` over the full corpus
- instead:
  - collect candidates through
    `psql_bm25s_am_collect_query_candidate_ids()`
  - keep the existing filtered top-k behavior on the resulting candidate set
  - preserve the existing visibility refill path when the first top-k slice is
    not enough

Result:

- cold run looked misleading because the first backend hit now pays for
  candidate workspace initialization
- warmed query-only A/B was clearly positive:
  - `fiqa`: `+46.86%`
  - `quora`: `+16.74%`

Interpretation:

- the duplicated full-corpus `must_counts` / `excluded` pass in the raw query
  API was still paying old costs even after the collector had been optimized
- reusing the collector lets raw filtered queries benefit from the same
  `MUST`-shape specializations already proven in filtered ordered scans
- the first query on a fresh backend is more expensive because candidate
  workspace allocation moves onto this path, so warmed comparisons are the
  right decision metric here

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: verified raw-query path ranks only positive-term candidates

Tried:

- rewired `psql_bm25s_am_prepare_verified_query_search_state()` so that,
  when the query has positive term ids, it:
  - collects candidate ids from the union of positive terms
  - ranks only that candidate set with `topk_subset`
  - falls back to full candidate-set ranking only when verification needs
    more than the initial `k`
- this replaces the old behavior of ranking the full corpus first and only
  then verifying phrase / boolean-AST matches

Result:

- very strong positive signal on warmed short query-only A/B
  (`50` cases, `1` warmup per dataset):
  - `fiqa`: `+2647.07%`
  - `quora`: `+14496.23%`

Interpretation:

- the verified raw-query path had been paying full-corpus top-k cost even
  though phrase and boolean-AST matches must live inside the union of the
  query's positive terms
- trimming ranking down to that candidate set removes the dominant waste
  before the expensive verification step even begins
- this is the same structural lesson as the earlier filtered-query wins:
  candidate-set specialization matters more than micro-optimizing the scorer

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: verified raw-query path reuses full candidate ranker

Tried:

- after restricting verified raw queries to positive-term candidates, swapped
  the remaining ranking step over to
  `psql_bm25s_am_rank_candidate_ids()` when `weight_mask` is absent
- motivation:
  - try to shrink scoring work from full-corpus `scores_from_ids()` down to
    candidate-restricted sparse ranking as well

Result:

- rejected on warmed short query-only A/B
  - `fiqa`: `-13.05%`
  - `quora`: `-15.74%`

Interpretation:

- verified raw queries do benefit from candidate trimming before ranking
- but once the candidate set is already narrowed, forcing the full
  candidate-ranker here is still worse than the simpler
  `scores_from_ids() + topk_subset()` path
- the extra machinery for candidate-restricted ranking does not repay itself
  on this verified-query workload shape

Decision:

- reject
- keep only the candidate-trimming optimization

### 2026-04-01: defer ordered phrase ranking only for large candidate sets

Tried:

- profiled the post-lazy-verification phrase scan path and found the next
  dominant hotspot in `psql_bm25s_am_scan_init()`, specifically the full
  ordered candidate ranking work under `psql_bm25s_topk_subset(...)`
- first prototype:
  - rank only an initial prefix for ordered phrase/grouped scans
  - expand the ranked window lazily if the executor keeps consuming rows
  - result was mixed:
    - `quora`: `+34.95%`
    - `fiqa`: `-5.93%`
- narrowed the trigger so the deferred-ranking path only activates when
  `candidate_len >= 4096`

Result:

- with the narrower trigger, the same phrase-scan harness turned strongly
  positive on both datasets:
  - `fiqa`: `+97.09%`
  - `quora`: `+217.53%`

Interpretation:

- the idea itself is useful, but only when startup ranking is clearly too
  expensive relative to the expected result consumption
- applying it too broadly hurts medium candidate sets, where the extra
  deferred-ranking machinery does not pay for itself
- once restricted to genuinely large candidate sets, it removes the worst
  startup sorting cost while still preserving exact verification

Decision:

- keep, but only with the narrow trigger
- committed after `installcheck` passed

### 2026-04-01: compact multi-token phrase candidate intersections in place

Tried:

- profiled the narrowed deferred-ranking version and found the next hotspot
  had shifted back into phrase candidate planning, especially
  `psql_bm25s_am_collect_phrase_term_candidate_ids(...)`
- the old multi-token phrase path still:
  - collected a fresh candidate array for each token
  - allocated a second array for every intersection step
  - copied the shrinking candidate set through repeated
    `collect_candidate_ids_from_query_ids(...) + intersect_candidate_id_sets()`
- replaced that with an in-place intersection loop:
  - seed from the rarest token as before
  - for each remaining token, mark its posting list in
    `candidate_workspace`
  - compact the existing `candidate_ids` array in place
  - clear the marks and continue

Result:

- positive on both phrase-scan A/B datasets:
  - `fiqa`: `+23.26%`
  - `quora`: `+3.53%`

Interpretation:

- once deferred ranking removed the worst ordered-scan startup cost, the next
  waste was repeated intermediate candidate-set allocation during phrase
  planning
- the phrase terms used in the local harness are overwhelmingly short quoted
  phrases, so replacing per-token temporary arrays with in-place compaction
  saves both allocation churn and extra candidate copying
- the gain is larger on `fiqa`, where the remaining phrase-planning overhead
  is a bigger fraction of total query cost

Decision:

- keep
- committed after `installcheck` passed

### 2026-04-01: exact expansion inside phrase-term candidate planning

Tried:

- after the single exact term/phrase query-plan fast path, profiled the updated
  phrase scan and looked for another cheap way to cut time inside
  `psql_bm25s_am_collect_phrase_term_candidate_ids(...)`
- the idea was simple:
  - when a phrase term is not a prefix term, skip the generic
    `expand_query_term_ids(...)` helper
  - call `expand_exact_query_term_ids(...)` directly instead
  - this avoids the generic grow/realloc path and should, in theory, reduce
    per-term planning overhead for exact phrase tokens

Result:

- initial short A/B was misleadingly mixed, so reran a steadier
  `query-only / repeats=5` comparison
- rejected on the stabilized rerun:
  - `fiqa` raw phrase query: `-3.11%`
  - `fiqa` phrase scan: `-3.53%`
  - `quora` raw phrase query: `-11.50%`
  - `quora` phrase scan: `-14.45%`

Interpretation:

- the generic helper was not the real cost center here
- the exact helper still pays the same lower-bound lookup work, and the tighter
  allocation shape did not offset the extra branch / helper split in the hot
  phrase-term collector
- the earlier large positive on `quora` was noise; once rerun with a steadier
  query-only sample, the change was consistently negative

Decision:

- reject
- keep the older query-plan fast path, but do not extend exact expansion into
  phrase-term candidate collection

### 2026-04-01: single exact query verification without `deconstruct_array`

Tried:

- moved one layer lower, into the remaining `text[]` verification hotspot
- added a narrow verifier fast path for:
  - one exact term
  - one exact quoted phrase
- the prototype skipped `deconstruct_array(...)` and instead iterated the
  `text[]` payload with `array_create_iterator(...)`, matching tokens directly
  in a streaming pass

Result:

- rejected on stabilized `query-only / repeats=5` phrase harness reruns:
  - `fiqa` raw phrase query: `-11.24%`
  - `fiqa` phrase scan: `-11.38%`
  - `quora` raw phrase query: `-5.60%`
  - `quora` phrase scan: `-7.00%`

Interpretation:

- `deconstruct_array(...)` is visible in the profile, but replacing it with the
  iterator API made the hot path slower
- for these short phrase workloads, the iterator's per-element machinery costs
  more than the existing one-shot array expansion
- this means the next useful storage-side improvement is more likely to come
  from reducing candidate verification volume, not from swapping in the generic
  array iterator

Decision:

- reject
- do not pursue `array_create_iterator(...)` as a verifier fast path here

### 2026-04-01: in-place AST and phrase candidate merges

Tried:

- reused the existing candidate buffers for:
  - positive boolean-AST `AND` / `OR` merges
  - legacy phrase-query `MUST` / `SHOULD` clause merges
- the goal was to avoid the extra allocation and copy done by the generic
  `intersect_candidate_id_sets(...)` and `union_candidate_id_sets(...)`
  helpers during recursive candidate planning

Result:

- rejected on stabilized phrase-AST reruns:
  - `fiqa` raw phrase-AST: `+4.71%`
  - `fiqa` phrase-AST scan: `-7.96%`
  - `quora` raw phrase-AST: `-2.70%`
  - `quora` phrase-AST scan: `-4.54%`

Interpretation:

- the allocation saved by the in-place merge is too small to dominate these
  workloads
- the extra branchy ownership logic and larger in-place mutation costs erased
  the benefit, especially on the scan path
- this suggests the remaining planner cost is no longer “merge allocation
  overhead”; it is now elsewhere in the query pipeline

Decision:

- reject
- keep the simpler merge helpers

### 2026-04-01: single-token posting copy fast path

Tried:

- added a narrow fast path in
  `collect_candidate_ids_from_query_ids(...)` for `query_len == 1`
- instead of using the sparse workspace and touched-doc bookkeeping, the
  prototype copied the token's posting list directly into the candidate array

Result:

- rejected because the representative phrase harness regressed badly:
  - `fiqa` raw phrase query: `-29.10%`
  - `fiqa` phrase scan: `-26.34%`
  - `quora` raw phrase query: `-29.46%`
  - `quora` phrase scan: `-30.98%`
- a phrase-AST sample was mildly positive, but not enough to offset the broad
  regression on the simpler phrase workload

Interpretation:

- the direct posting-copy path did not behave like the sparse collector path in
  the representative phrase workload
- even where it helped a few AST cases, the broad negative signal means this is
  the wrong abstraction for the general candidate collector
- this path is too central to keep on mixed evidence

Decision:

- reject
- do not special-case `query_len == 1` in the generic candidate collector

### 2026-04-01: direct `text[]` payload verification

Tried:

- moved below the planner and candidate-collection layers into the remaining
  verification hot path for phrase / AST queries
- added a direct `text[]` payload walker that:
  - iterates the packed array payload without `deconstruct_array(...)`
  - compares exact terms, prefixes, and phrases against raw varlena text
  - evaluates the boolean AST directly over that streaming representation

Result:

- the broad prototype showed mixed signal:
  - `fiqa` raw phrase query: `-60.77%`
  - `fiqa` raw phrase-AST: `+2.77%`
  - `fiqa` phrase-AST scan: `+31.55%`
  - `quora` raw phrase query: `+4.01%`
  - `quora` raw phrase-AST: `+9.23%`
  - `quora` phrase-AST scan: `+22.22%`

Follow-up narrowing attempts:

- boolean-AST-only gate:
  - `fiqa` raw phrase query: `-66.88%`
  - `fiqa` raw phrase-AST: `+4.38%`
  - `fiqa` phrase-AST scan: `+9.86%`
  - `quora` raw phrase query: `+28.99%`
  - `quora` raw phrase-AST: `+7.56%`
  - `quora` phrase-AST scan: `+16.66%`
- AST callsite-only routing:
  - `fiqa` raw phrase query: `-63.87%`
  - `fiqa` raw phrase-AST: `+4.98%`
  - `fiqa` phrase-AST scan: `-10.88%`
  - `quora` raw phrase query: `+40.82%`
  - `quora` raw phrase-AST: `+10.67%`
  - `quora` phrase-AST scan: `+17.66%`

Interpretation:

- the idea can help some AST-heavy verification paths
- but it is not robust enough on the representative phrase workloads
- the especially large negative swings on `fiqa` mean this is not a safe
  branch-wide optimization, even after narrowing the trigger
- at this point the verification layer has crossed from “cheap specialization”
  into “low-level representation work with unstable payoff”

Decision:

- reject on this branch
- do not keep the direct payload verifier
- if revisited later, it should come back only as a deeper storage-format
  redesign with dedicated benchmarks, not as another local hot-path tweak

### 2026-04-01: branch closeout after Tantivy-inspired exploration

What converted into stable wins on this branch:

- top-k collection specialization
- filtered ordered candidate restriction
- full ranking of candidate subsets
- single-MUST / two-MUST boolean candidate planning
- raw verified query candidate restriction
- positive boolean-AST candidate planning, including OR shapes
- phrase candidate pruning in:
  - raw phrase queries
  - phrase scans
  - positive AST phrase planning
  - boolean-AST phrase scans
- phrase-side lazy ranking / verification and token-length caching
- fast-path single exact query planning

What did not survive repeated A/B validation:

- generic query parse caches
- full exact-vocabulary lookup structures
- clause workspace reuse
- sparse workspace reuse for candidate collection
- small sort / stack-buffer micro-tweaks
- generic verifier API swaps such as `array_create_iterator(...)`
- posting-copy shortcuts in the generic collector
- direct `text[]` payload verification in the current storage layout

Research status:

- the cheap, branch-local ideas we can reasonably absorb from the Tantivy
  comparison are now effectively exhausted
- remaining meaningful directions are larger design shifts:
  - deeper storage / representation work
  - stronger heap/text fetch redesign
  - more architectural query-state reuse
- those are no longer “one more narrow hot-path tweak”; they deserve a
  separate design and benchmark cycle

Next step:

- stop the micro-optimization loop here
- full local `main` vs `codex/tantivy-followup-planning` comparison:
  completed and archived in
  [`docs/performance/data/raw/tantivy-followup-local-main-vs-branch-2026-04-02`](docs/performance/data/raw/tantivy-followup-local-main-vs-branch-2026-04-02)
- final full-compare outcome:
  - `psql_bm25s_ids`: median `+18.60%`, wins `14/15`
  - `psql_bm25s_text`: median `+24.52%`, wins `13/15`
- the remaining losses are concentrated in very small or noisy slices:
  - `arguana / ids`
  - `arguana / text`
  - `trec-covid / text`
- those losses were kept in the archive and analysis write-up rather than
  optimized away by special-casing benchmark outliers
- this closes the Tantivy-inspired branch-local exploration cycle; the next
  step is merge review rather than more micro-optimization
