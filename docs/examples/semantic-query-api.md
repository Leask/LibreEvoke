# Semantic Query API

Semantic-enabled and BM25 indexes share one application API:

```sql
ii42_search(
    index_name regclass,
    query_text text,
    k int4 DEFAULT 10,
    weight_mask real[] DEFAULT NULL,
    lowercase boolean DEFAULT NULL,
    stopwords text[] DEFAULT NULL,
    stem_english boolean DEFAULT NULL,
    fold_diacritics boolean DEFAULT NULL
)
RETURNS SETOF ii42_result_hit
```

## Dispatch

`ii42_search(...)` reads the stored index options:

- `sae = false`: exact BM25 path;
- `sae = true`: shared query encoder plus one unified page-native scorer.

Semantic search rejects BM25-only overrides and `weight_mask`. The model
checkout owns query normalization, atom identity, and score calibration.

## Result

`ii42_result_hit` contains `ctid`, index-local `doc_id`, and `score`.

```sql
SELECT source.id, hit.score
FROM ii42_search('docs_search_idx'::regclass, 'query text', 20) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

Join by `ctid` in the same statement. Do not persist `ctid` or `doc_id` as a
business identifier.

## Readiness

```sql
SELECT ii42_index_status('docs_search_idx'::regclass);
```

Semantic search requires a valid checked root, shared runtime, model checkout,
artifact digests, and matching runtime-contract signature. Any mismatch fails
closed; it does not fall back to BM25.

## Progressive Visibility

SAE is eventual-only and lexical-first. A committed changed row can be
lexical-searchable before shared workers add semantic atoms. Both states live
under the same root/linked-L0 authority and are read by the same scorer.

Heap MVCC hides aborted, superseded, and deleted rows. Maintenance completion
cannot attach stale model output to a replaced document version.

## Security And Limits

- Caller needs `SELECT` on the indexed table.
- Row-level-security tables are rejected.
- Partitioned parent indexes are not globally queryable.
- Internal semantic encoder/scorer functions remain revoked from `PUBLIC`.
- Exact-BM25 operators and diagnostics do not dispatch to semantic scoring.

The common teardown function is `ii42_index_drop(...)`.

See [API Reference](../api-reference.md) and
[Query Semantics](../query-semantics.md).
