# Multi-Column Fusion Indexes

This page describes the current multicolumn `ii42` index feature.

The goal is to support one BM25 index over several homogeneous
text-like columns without turning the feature into a hidden tax on the
existing single-column hot path.

## What This Feature Is

A multicolumn fusion index lets one `ii42` index treat multiple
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
    ON docs USING ii42 (title_tokens, body_tokens);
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

The default multicolumn index is not a full field-aware BM25F design.

It does not keep separate:

- per-field scores
- per-field length normalization
- per-field explain output
- per-field query masks inside one index

If you need per-field weighting or per-field retrieval semantics, use
the single-index field-aware mode enabled by `field_aware = true` and
documented in [Field-Aware Indexes](field-aware-indexes.md). Historical
multi-index fusion helpers remain owner-only diagnostics documented in
[Multi-Field Search](multi-field-search.md).

## Field-Aware Index

For multicolumn `text[]`, `varchar[]`, `text`, or `varchar` indexes, the
index can preserve field identity inside one BM25 payload:

```sql
CREATE INDEX docs_field_bm25_idx
    ON docs USING ii42 (title_tokens, body_tokens)
    WITH (field_aware = true);
```

This mode stores field-scoped internal tokens. Applications query it through
`ii42_search(...)`, which uses equal field weights. Extension owners can use
the following diagnostic when validating custom query-time field weights:

```sql
SELECT d.id, h.score
FROM ii42_field_aware_query_tokens(
    'docs_field_bm25_idx'::regclass,
    ARRAY['bird'],
    ARRAY['title_tokens', 'body_tokens'],
    ARRAY[3.0, 1.0]::real[],
    10
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

For scalar text columns, `ii42_field_aware_query(...)`
tokenizes the query text with the index text options before the
field-aware search.

`ii42_search(...)` searches all indexed fields with equal weight on
`field_aware = true` indexes for token and simple raw term queries. Owner-only
field-aware diagnostics can select a field subset or custom per-field weights.
Complex raw-query semantics such as phrases and boolean filters remain
available on non-field-aware fused indexes.

This is one BM25 payload with field-scoped terms, not BM25F and not
multiple internal sub-indexes. Combined document length
normalization still applies.

## Current Query Surface

The application API for multicolumn fusion indexes is:

- `ii42_search(...)`

Example application query:

```sql
SELECT d.id, h.score
FROM ii42_search(
    'docs_fused_bm25_idx'::regclass,
    'cat bird',
    10
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

Owner-only exact diagnostics may additionally use `ii42_query_tokens(...)`,
`ii42_query(...)`, and prepared-query helpers built on the same regclass
retrieval path. For example:

```sql
SELECT d.id, h.score
FROM ii42_query(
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

- use `ii42_search(...)` for multicolumn fusion indexes
- use operator scans on single-column indexes
- on `field_aware = true` multicolumn indexes, `ii42_search(...)` searches all
  fields with equal weight for token and simple raw term queries
- extension owners may use `ii42_field_aware_query_tokens(...)` or
  `ii42_field_aware_query(...)` when a `field_aware = true`
  diagnostic needs custom field weights or a field subset

## Build And Refresh Semantics

The fused token stream is materialized during:

- initial index build
- foreground mutation into the relation-owned linked L0
- explicit `REINDEX`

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

This is a deliberate tradeoff. The feature is a fused-document index,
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

Do not use the default fused-document multicolumn index when:

- you need `title^3 + body^1` style weighting inside one query
- you need field-isolated phrase semantics
- you want SQL operator scans over the same index

For owner-only exact reference comparisons, keep separate single-column
indexes and use:

- `ii42_fusion_query_weighted(...)`
- `ii42_fusion_query_fields(...)`
- `ii42_fusion_query(...)`

For the product route, use one multicolumn index and `ii42_search(...)`. If
field identity is more important than BM25F-style field normalization, use
`field_aware = true`; custom-weight helpers remain owner-only diagnostics.
See [Multi-Field Search](multi-field-search.md) and
[Field-Aware Indexes](field-aware-indexes.md).
