# BM25v Product API Planning

Generated at: `2026-05-23`

Status: active Source-Union V0 productization planning

## Current Gate Result

BM25v Source-Union V0 is ready to enter product API design:

- q100 C/Python parity passed on the 15-dataset Snowflake baseline;
- q300 C/Python parity passed on the same baseline;
- PostgreSQL-owned immutable generation storage safety smokes passed;
- same-machine BM25 main-path 10-run regression passed against `origin/main`;
- local `USING bm25v` user-table smoke passed with the product-shaped wrapper;
- field/term frontier remains research-only because materialization is still
  far above source-union.

Current readiness evidence is summarized in
[BM25v Productization Readiness](BM25v_Productization_Readiness.md). The
important product gate numbers are:

| Gate | Result |
| --- | --- |
| q100 wrapper parity | 1342 / 1342 queries passed, C/exact set overlap 1.0 |
| q300 wrapper parity | 3742 / 3742 queries passed, C/exact set overlap 1.0 |
| storage safety | index-relation MVCC/crash and generation MVCC/crash smokes passed |
| BM25 regression | ids QPS +4.37%; text QPS mean -1.29%, median +0.70% |
| q300 BM25s vs BM25v quality | BM25v product wrapper improves macro recall@100 by `+0.096243`, nDCG@10 by `+0.130718`, MAP@100 by `+0.130067`, and P@10 by `+0.052828` on the strict BEIR15 5k qrels-aware window. |

The Source-Union V0 gate is now saved as milestone
`bm25v-milestone-2-source-union-v0`.

The Deep Fusion Gate has completed. It did not beat Source-Union V0 under the
current exact-BM25v product constraints. ACORN/NaviX-style real escape roots
remain research-only because RabitQ/BM25VP1-like roots preserve quality but
behave like broad source scoring, while kNN/VectorChord-like roots reduce root
cost but lose q100 parity.

Product API work should now proceed on the Source-Union V0 path. The detailed
engineering sequence is tracked in
[BM25v Productization Plan](BM25v_Productization_Plan.md). The final research
decision is archived in
[BM25v Exploration Final Closeout](BM25v_Exploration_Final_Closeout.md).

## Current Internal Shape

The accepted V0 execution model is generation-owned source-union:

- `BM25VP1` owns vector PQ/ADC candidate metadata;
- `BM25VR2` owns lexical row-score postings;
- optional `BM25VV1` can provide full-vector rerank diagnostics;
- `BM25VS1` remains diagnostic-only and must not hide missing production
  metadata;
- final ranking is exact fixed-score rerank over the union candidate set.

The access method exists today as:

```sql
CREATE ACCESS METHOD bm25v TYPE INDEX HANDLER psql_bm25s_bm25v_handler;

CREATE OPERATOR CLASS bm25v_bytea_ops
DEFAULT FOR TYPE bytea USING bm25v AS
    OPERATOR 1 = (bytea, bytea);
```

That shape is intentionally narrow. In the experimental V0 product surface, the
`USING bm25v(segment)` index is a PostgreSQL-owned generation storage relation,
not an AM-native heap-table build path over the user table. The repository
builder reads heap fields, produces generation-owned `BM25VP1` / `BM25VR2` /
`BM25VI1` sections, publishes the segment into that storage index, and the
query wrapper joins back to the source heap through captured `ctid`. A future
native `ambuild` path can hide this bridge behind normal DDL, but V0 should not
pretend that the storage relation is already that final API.

## Public Contract V0

BM25v V0 should expose one logical hybrid index backed by Source-Union V0.
The public contract is intentionally smaller than the research implementation.

### Ranking

The default ranking contract is fixed-score fusion with exact final rerank:

```text
score =
    bm25_weight * bm25_norm(raw_bm25, bm25_pivot)
  + vector_weight * vector_norm(distance, vector_metric)
```

V0 defaults:

| Parameter | Default | Contract |
| --- | --- | --- |
| `bm25_weight` | `1.0` | Global lexical component weight. |
| `vector_weight` | `1.0` | Global vector component weight. |
| `bm25_pivot` | `8.0` | Stable BM25 normalization pivot used by the Source-Union gate. |
| `top_k` | `100` | Default result count when the caller does not specify one. |

The source scheduler, source windows, PQ internals, and compact shaping policy
must not affect final scoring truth. They may change candidate work, but the
returned rows are ranked by the exact fused rerank formula above.

### Vector Semantics

V0 supports one vector field per BM25v index.

| Item | Contract |
| --- | --- |
| Metric | `l2` first. Other metrics require a new gate. |
| Dimension policy | Fixed per index. Build rejects mixed or missing dimensions. |
| Baseline dimension | Snowflake normalized 256-d is the development and gate baseline. |
| Query validation | Query vector dimension must match the index dimension. |
| NULL policy | Rows without a valid vector are rejected during V0 build. |

Vector acceleration is an internal `BM25VP1` source detail. RabitQ,
VectorChord-style roots, PQ/ADC ordering, preload behavior, and exact rerank
payloads are not public knobs.

### Text Semantics

V0 supports multiple text fields in one BM25v index.

| Item | Contract |
| --- | --- |
| Field declaration | Explicit field names at build time. |
| Query weights | JSON object keyed by declared field name. |
| Default field weights | Equal weight for every declared text field. |
| Missing query weight | Uses the default equal field weight. |
| Unknown query field | Rejected. |
| NULL/empty text | Contributes no tokens for that field. |

Text tokenization follows the existing psql_bm25s text option defaults unless
the future build helper explicitly accepts a narrower BM25v text option set.
Lexical acceleration is an internal `BM25VR2` source detail and must preserve
BM25 semantics.

### Consistency And Maintenance

BM25v V0 targets knowledge-base workloads, so the first product contract is:

| Item | Contract |
| --- | --- |
| Default consistency | `eventual`. |
| V0 maintenance | Explicit rebuild/refresh. |
| Mutable realtime writes | Deferred until immutable generation publish is product-stable. |
| Failed publish | Must remain invisible. |
| Successful publish | Must survive restart and be visible to new readers. |

Realtime mutable maintenance is intentionally not part of the first public
BM25v contract. Adding it before immutable generation build/query is stable
would couple two unsolved problems.

### Public And Diagnostic Boundaries

The first user-facing surface should contain:

| Surface | Status |
| --- | --- |
| `CREATE INDEX ... USING bm25v(segment)` | Experimental generation-storage relation used by the V0 builder. |
| `CREATE INDEX ... USING bm25v (...)` over user fields | Target DDL shape, not implemented yet. |
| `scripts/bm25v_build_index_from_table.py` | Experimental V0 table-to-generation builder. |
| `psql_bm25s_bm25v_query(...)` | Product-shaped rowset wrapper over Source-Union V0. |
| `psql_bm25s_bm25v_explain(...)` | Product-shaped JSON explain wrapper. |

The following remain diagnostics and must not be documented as stable API:

| Diagnostic family | Reason |
| --- | --- |
| `psql_bm25s_bm25v_index_query_source_union(...)` | Validates Source-Union internals, not a user query API. |
| `psql_bm25s_bm25v_index_query_source_union_explain(...)` | Internal telemetry and parity gate. |
| `psql_bm25s_bm25v_index_inspect(...)` | Storage inspection. |
| `psql_bm25s_bm25v_index_layout_inspect(...)` | Storage inspection. |
| File or `bytea` segment scanners | Test and fixture bridge only. |
| `BM25VS1` score-table paths | Diagnostic bridge only; production path must use `BM25VP1` + `BM25VR2`. |
| Field/term frontier variants | Research-only after materialization gate failure. |

This completes the Phase 1 contract lock. The next engineering step is a real
heap-table generation build path, not another diagnostic wrapper over `bytea`
segments.

## Product API Goal

The first public API should make BM25v look like one logical hybrid index:

```sql
CREATE INDEX articles_bm25v_idx
ON articles
USING bm25v (
    title,
    body,
    embedding
)
WITH (
    text_fields = 'title:2.0,body:1.0',
    vector_field = 'embedding',
    vector_metric = 'l2',
    vector_dimensions = 256,
    consistency = 'eventual'
);
```

The exact syntax can change during implementation, but the product direction
should stay stable:

- users declare text fields and one vector field in one BM25v index;
- query-time weights are explicit;
- ranking semantics are fixed-score fusion with exact final rerank;
- research knobs such as scheduler constants, VU generations, PQ internals,
  shard allocator choices, and frontier variants are not public options.

## Proposed Query Surface

Start with one rowset-returning query function. The implemented V0 wrapper
uses explicit query tokens and field labels while the final `text_query`
parser is deferred:

```sql
SELECT *
FROM psql_bm25s_bm25v_query(
    'articles_bm25v_idx'::regclass,
    query_vector => $1::real[],
    query_terms => ARRAY['how', 'to', 'use', 'a', 'computer']::text[],
    field_names => ARRAY['title', 'body']::text[],
    field_weights => ARRAY[2.0, 1.0]::real[],
    bm25_weight => 1.0,
    vector_weight => 1.0,
    top_k => 100
);
```

Return columns:

| Column | Meaning |
| --- | --- |
| `doc_id` | configured document id or encoded `ctid` from the V0 builder |
| `ctid` | heap TID from the generation-owned `BM25VI1` map, or `NULL` when unavailable |
| `rank` | one-based rank after exact fused rerank |
| `score` | final fused score after exact rerank |
| `bm25_score` | weighted BM25 component used in `score` |
| `vector_score` | weighted vector component used in `score` |
| `generation_id` | immutable generation used by the scan |

The V0 builder now writes the heap TID map as generation-owned metadata.
`ctid` is a heap lifecycle identity, not a durable application id; table rewrites
or rebuilding the generation can change it. Component score columns are
extracted from the same generation-owned Source-Union score source that
produces the final fused score.

The first public query API should be rowset-first. It should not expose packed
result types or require callers to manage source windows.

## Diagnostic Surface To Keep

Keep diagnostic functions, but label them as internal/experimental in docs:

- `psql_bm25s_bm25v_index_inspect(...)`
- `psql_bm25s_bm25v_index_layout_inspect(...)`
- `psql_bm25s_bm25v_index_query_source_union(...)`
- `psql_bm25s_bm25v_index_query_source_union_explain(...)`

These are necessary until the public query API reaches feature parity with the
V0 gate. They should not be positioned as the stable user API.

## Diagnostic Surface To Avoid Promoting

Do not promote these families into public documentation:

- file or `bytea` segment scanners;
- explicit fused-frontier functions that accept row-score arrays;
- owned-score functions that depend on `BM25VS1`;
- field/term frontier variants;
- scheduler knob experiments;
- source-union overlay helpers.

They can remain in SQL while BM25v is experimental, but public docs should keep
them under diagnostics or omit them.

## Implementation Sequence

1. Lock the product contract: ranking formula, field declaration, metric,
   dimensions, consistency, and excluded diagnostics. Done in this checkpoint.
2. Add a real index declaration/build path for base-table fields. Started with
   `scripts/bm25v_build_index_from_table.py`; AM-native `ambuild` is still
   pending.
3. Store BM25v build parameters in the metapage or generation directory.
4. Build a generation from heap text fields and a vector field, producing
   `BM25VP1` and `BM25VR2`. Started by the V0 builder.
5. Add the first public rowset query wrapper over the Source-Union executor.
   Done as `psql_bm25s_bm25v_query(...)`.
6. Add explain output for the public wrapper. Done as
   `psql_bm25s_bm25v_explain(...)`.
7. Add compact source shaping behind broad Source-Union fallback.
8. Add RabitQ/VectorChord-style acceleration inside `BM25VP1`.
9. Add block-max/WAND-style lexical pruning inside `BM25VR2`.
10. Re-run q100/q300 parity using the public wrapper, not only the diagnostic
    source-union function.
11. Run BM25 main-path 10-run regression after any AM or SQL changes.
12. Only then document BM25v as experimental user-facing functionality.

## Open Decisions

| Decision | Current direction |
| --- | --- |
| Vector type support | Start with `vector`/`halfvec` only if available. Keep `float4[]` as diagnostic bridge, not the preferred public path. |
| Multiple vector fields | Out of V0 scope; one vector source is enough for the first product API. |
| Text field declaration | Explicit build-time field list plus query-time JSON weights. |
| Consistency policy | Default `eventual`; realtime held until mutable maintenance is designed. |
| Maintenance | V0 requires explicit rebuild/refresh; background mutable-tail maintenance is a later phase. |
| API stability | BM25v remains experimental until one product wrapper passes q100/q300 and storage gates. |

## Next Concrete Step

Before implementing more public surface, run one final bounded performance
squeeze:

1. keep `BM25VP1` optimization exact-fallback/certified; RabitQ and
   VectorChord-style roots remain diagnostic unless they preserve q100/q300
   exact set parity and do not widen rerank rows;
2. test `BM25VR2` block-max/WAND-style pruning only if it can happen before
   dense lexical materialization while preserving exact BM25 scoring;
3. avoid fixed `top256` / `top512` source limits as default unless broad
   fallback certifies them;
4. compare remaining algorithmic wins against product-path wins such as build
   metadata, inspect, prewarm/cache, and cold/hot query lifecycle.

Then implement the experimental API/DDL path in the smallest safe order:

1. Keep the V0 default executor as Source-Union over generation-owned
   `BM25VP1` + `BM25VR2`.
2. Keep `psql_bm25s_bm25v_query(...)` and
   `psql_bm25s_bm25v_explain(...)` as the only product-shaped SQL entrypoints.
3. Add a documented experimental build flow for normal heap tables. The first
   version may remain a helper-driven publish into a `USING bm25v(segment)`
   index; AM-native heap `ambuild` is a later hardening step.
4. Store enough declared field/vector metadata in the generation or metapage
   for `inspect` / `explain` to report what was built.
5. Add one small docs page showing a table build, generation publish, query,
   explain, inspect, and rebuild/compact lifecycle.
6. Re-run the local user-table smoke and BM25 main 10-run regression after any
   C/SQL/API changes.

Do not expose source scheduler knobs, fused-frontier variants, `BM25VS1`,
file/bytea segment scanners, VU version switches, or field/term frontier
diagnostics as public API.
