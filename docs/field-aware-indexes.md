# Field-Aware Indexes

`ii42` retains two field-aware storage/comparison shapes:

- owner-only fusion of separate single-column indexes for diagnostics
- one multicolumn index with `field_aware = true`

The second shape is the product mode. It preserves field identity inside one
BM25 payload without building one index per field. Applications query it
through `ii42_search(...)` with equal field weights; custom query-time weights
remain owner-only diagnostics.

## When To Use This

Use a field-aware index when:

- the table has several searchable text-like fields
- one index object is operationally simpler than several field indexes
- owner-run diagnostics need weights such as `title^3 + body^1`
- BM25F-style per-field length normalization is not required

For an owner-only field-isolated reference model, keep separate field indexes
and use the diagnostic helpers documented in
[Multi-Field Search](multi-field-search.md).
For columns that are simply one logical document, use the default fused
multicolumn index documented in
[Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

## Supported Column Types

Field-aware indexes are available for multicolumn indexes whose
indexed columns are all one of these homogeneous text-like types:

- `text[]`
- `varchar[]`
- `text`
- `varchar`

Scalar `text` and `varchar` fields are tokenized with the index text options
before the field-scoped tokens are stored.

## Build An Index

Pretokenized fields:

```sql
CREATE INDEX docs_field_bm25_idx
    ON docs USING ii42 (title_tokens, body_tokens)
    WITH (field_aware = true);
```

Scalar text fields:

```sql
CREATE INDEX docs_text_field_bm25_idx
    ON docs USING ii42 (title, body)
    WITH (
        field_aware = true,
        text_lowercase = true,
        text_fold_diacritics = true
    );
```

`field_aware = true` is opt-in. Without it, the same multicolumn index is a
fused-document index: columns are appended into one logical token stream and
field identity is not preserved.

## Application Query

Applications use the same product entrypoint as every other index:

```sql
SELECT d.id, h.score
FROM ii42_search(
    'docs_field_bm25_idx'::regclass,
    'bird migration',
    10
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

This searches every field with equal weight.

## Owner-Only Field-Weight Diagnostics

Extension owners may use `ii42_field_aware_query_tokens(...)` for token-array
diagnostics:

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

For scalar `text` or `varchar` diagnostics, use
`ii42_field_aware_query(...)` so the query text is tokenized with
the index text options before field-aware retrieval:

```sql
SELECT d.id, h.score
FROM ii42_field_aware_query(
    'docs_text_field_bm25_idx'::regclass,
    'bird migration',
    ARRAY['title', 'body'],
    ARRAY[3.0, 1.0]::real[],
    10
) AS h
JOIN docs AS d ON d.ctid = h.ctid
ORDER BY h.score DESC, d.id;
```

Pass `NULL` for weights, or omit the argument, to use equal weights.

## Generic Query Behavior

Owner-only exact APIs also work on field-aware indexes:

- `ii42_query_tokens(...)`
- `ii42_query(...)`

On `field_aware = true` indexes, these diagnostics search every indexed field
with equal weight for token queries and simple raw term queries. Explicit
field-aware diagnostics can use custom weights or only a subset of fields.

Complex raw-query semantics such as phrase and boolean filters remain
available on non-field-aware fused indexes. Field-aware generic raw queries
intentionally reject complex raw query forms instead of silently applying
non-field-aware planning to field-scoped terms.

## Internal Semantics

The field-aware engine stores field-scoped internal tokens in one BM25 payload.
For example:

- `title_tokens = ARRAY['bird']` becomes one internal token namespace
- `body_tokens = ARRAY['bird']` becomes a different internal token namespace
- a query over both fields scores both streams and sums the weighted scores

This gives one multicolumn BM25 index with query-time field weighting. It is
not BM25F:

- document length normalization uses the combined indexed document length
- there is no per-field length normalization
- there is no per-field explain output
- phrase and boolean verification are not field-isolated in the generic path

The implementation keeps the single-column hot path and the default
multicolumn fused-document path separate. Field-aware behavior is used only
when `field_aware = true` is set on a multicolumn text-like index.

## Choosing A Multi-Field Shape

Use separate field indexes when:

- field-local phrase or verification semantics are required
- per-field explainability matters
- isolated rebuild and maintenance per field is more important than having
  one index object

Use a default multicolumn fused-document index when:

- the columns are really one logical search document
- field weights are not needed
- phrase matching across column boundaries is acceptable

Use `field_aware = true` when:

- one multicolumn index object is preferred
- query-time field weights are required
- BM25F-style per-field normalization is not required

## Current Limits

The current field-aware engine deliberately does not implement:

- BM25F scoring
- per-field length normalization
- per-field explain output
- SQL operator scans over multicolumn indexes
- field-isolated complex raw-query planning

Those limits are part of the current contract, not unfinished work in this
feature.
