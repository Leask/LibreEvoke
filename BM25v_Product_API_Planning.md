# BM25v Product API Planning

Generated at: `2026-05-20`

Status: active Source-Union V0 productization planning

## Current Gate Result

BM25v Source-Union V0 is ready to enter product API design:

- q100 C/Python parity passed on the 15-dataset Snowflake baseline;
- q300 C/Python parity passed on the same baseline;
- PostgreSQL-owned immutable generation storage safety smokes passed;
- same-machine BM25 main-path 10-run regression passed against `origin/main`;
- field/term frontier remains research-only because materialization is still
  far above source-union.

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

That shape is intentionally narrow and diagnostic. It lets tests publish a
canonical BM25v segment into index-relation pages, but it does not let a normal
user declare text/vector fields directly.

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

Start with one rowset-returning query function:

```sql
SELECT *
FROM psql_bm25s_bm25v_query(
    'articles_bm25v_idx'::regclass,
    text_query => 'how to use a computer',
    query_vector => $1,
    text_weights => '{"title": 2.0, "body": 1.0}'::jsonb,
    vector_weight => 1.0,
    top_k => 100
);
```

Return columns:

| Column | Meaning |
| --- | --- |
| `ctid` | heap tuple identifier for joining back to the base table |
| `doc_id` | generation-local or configured document id |
| `score` | final fused score after exact rerank |
| `bm25_score` | lexical component used by final rerank |
| `vector_score` | vector component used by final rerank |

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
   dimensions, consistency, and excluded diagnostics.
2. Add a real index declaration/build path for base-table fields.
3. Store BM25v build parameters in the metapage or generation directory.
4. Build a generation from heap text fields and a vector field, producing
   `BM25VP1` and `BM25VR2`.
5. Add the first public rowset query wrapper over the Source-Union executor.
6. Add explain output for the public wrapper.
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
| Vector type support | Start with `vector`/`halfvec` only if available, otherwise require a `float4[]` diagnostic bridge. |
| Multiple vector fields | Out of V0 scope; one vector source is enough for the first product API. |
| Text field declaration | Prefer simple field list plus query-time JSON weights over embedding weights into the index definition. |
| Consistency policy | Reuse existing `consistency` vocabulary; default should be `eventual` for BM25v knowledge-base workloads, with realtime held until mutable maintenance is designed. |
| Maintenance | V0 can require explicit rebuild/refresh; background mutable-tail maintenance is a later phase. |
| API stability | BM25v remains experimental until one product wrapper passes q100/q300 and storage gates. |

## Next Concrete Step

Implement the smallest non-diagnostic build/query wrapper:

1. keep `bm25v_bytea_ops` for tests;
2. add a typed build helper that constructs and publishes a generation from a
   table, text field list, and vector field;
3. add `psql_bm25s_bm25v_query(...)` as the rowset user wrapper;
4. validate on a small local table first;
5. expand the parity harness to run through this wrapper.
