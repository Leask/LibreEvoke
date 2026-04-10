# Multi-Column Fusion Indexes

This page describes the current multicolumn `psql_bm25s` index feature.

The goal is to support one physical BM25 index over several homogeneous
text-like columns without turning the feature into a hidden tax on the
existing single-column hot path.

## What This Feature Is

A multicolumn fusion index lets one `psql_bm25s` index treat multiple
`text[]`, `varchar[]`, `text`, or `varchar` columns as one BM25
document.

Example:

```sql
CREATE TABLE docs (
    id bigint PRIMARY KEY,
    title_tokens text[],
    body_tokens text[]
);

CREATE INDEX docs_fused_bm25_idx
    ON docs USING psql_bm25s (title_tokens, body_tokens);
```

In the current implementation:

- the indexed columns must all share one type:
  - `text[]`
  - `varchar[]`
  - `text`
  - `varchar`
- the columns are fused in index-definition order
- `NULL` indexed columns are skipped
- the fused token stream is what BM25 sees for build, refresh, and
  direct regclass query APIs
- scalar `text` and `varchar` columns are tokenized with the index text
  options before fusion

This means the feature behaves like a single BM25 document assembled
from multiple tokenized sources.

## What This Feature Is Not

This is not a full field-aware BM25F design.

It does not keep separate:

- per-field scores
- per-field length normalization
- per-field explain output
- per-field query masks inside one physical index

If you need per-field weighting or per-field retrieval semantics, use
the stable multi-index fusion helpers documented in
[Multi-Field Search](multi-field-search.md).

## Current Query Surface

Recommended APIs for multicolumn fusion indexes:

- `psql_bm25s_search_tokens_result(...)`
- `psql_bm25s_search_query_result(...)`
- prepared-query helpers built on the same regclass retrieval path

Example token query:

```sql
SELECT d.id, h.score
FROM psql_bm25s_search_tokens_result(
    'docs_fused_bm25_idx'::regclass,
    ARRAY['cat', 'bird'],
    10,
    NULL
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

Example raw query:

```sql
SELECT d.id, h.score
FROM psql_bm25s_search_query_result(
    'docs_fused_bm25_idx'::regclass,
    'cat AND bird',
    10,
    NULL
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

## Current Operator Limitation

Multicolumn fusion indexes do not currently support the SQL operator
scan surfaces:

- `@@`
- `@@@`
- `<=>`

Those operator paths remain single-column surfaces in this version.

Reason:

- the operator scan path still assumes one indexed heap attribute for
  planner-visible filtering and ordering
- keeping those paths single-column avoids pushing extra complexity into
  the existing fast path

So the practical rule is:

- use direct regclass retrieval APIs for multicolumn fusion indexes
- use operator scans on single-column indexes

## Build And Refresh Semantics

The fused token stream is materialized during:

- initial index build
- auto-maintain delta recording
- index refresh / reindex

That keeps the storage format aligned with the existing single-column
core design. The current implementation does not introduce a second
posting format just for multicolumn indexes.

For scalar `text` and `varchar` columns:

- each non-NULL indexed column is tokenized with the index text options
- the resulting token streams are appended in index-column order
- the fused token stream is what gets indexed, refreshed, and verified

## Phrase And Boolean Semantics

Phrase and boolean matching operate over the fused token stream.

That means:

- phrase matching sees the fused token order
- phrase boundaries are not field boundaries
- `"cat bird"` can match if `cat` is at the end of one indexed column
  and `bird` is at the start of the next one in the fused order

This is a deliberate V1 tradeoff. The feature is a fused-document index,
not a field-isolated query model.

If that phrase behavior is not acceptable for your application, keep
separate field indexes and use weighted multi-index fusion instead.

## When To Use It

Use a multicolumn fusion index when:

- one logical search document is already spread across several tokenized
  columns
- you want one index object instead of several field indexes
- you do not need separate field weights inside that one index
- you are happy with fused-document phrase semantics

Typical examples:

- `title_tokens + body_tokens`
- `title_text + body_text`
- `headline_tokens + summary_tokens + body_tokens`
- several chunked text arrays that are already conceptually one search
  document

## When Not To Use It

Do not use a multicolumn fusion index when:

- you need `title^3 + body^1` style weighting inside one query
- you need field-isolated phrase semantics
- you want SQL operator scans over the same index

For those cases, keep separate single-column indexes and use:

- `psql_bm25s_search_weighted_queries(...)`
- `psql_bm25s_search_field_queries(...)`
- `psql_bm25s_search_fields(...)`

See [Multi-Field Search](multi-field-search.md).
