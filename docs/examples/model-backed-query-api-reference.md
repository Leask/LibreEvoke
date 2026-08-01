# Unified Query API Reference

`ii42_search(...)` is the only application query for both exact BM25 and the
semantic-enabled unified-posting index.

```sql
SELECT source.id, hit.score
FROM ii42_search(
    'docs_search_idx'::regclass,
    'neural retrieval for database memory',
    20
) AS hit
JOIN docs AS source ON source.ctid = hit.ctid
ORDER BY hit.score DESC, source.id;
```

## Signature

```text
ii42_search(
    index_name regclass,
    query_text text,
    k int4 = 10,
    weight_mask real[] = NULL,
    lowercase boolean = NULL,
    stopwords text[] = NULL,
    stem_english boolean = NULL,
    fold_diacritics boolean = NULL
) -> SETOF ii42_result_hit
```

The result contains `ctid`, scorer document ordinal in `doc_id`, and `score`.
Join `ctid` to the source table in the same statement.

## Dispatch

The index reloption `sae` is authoritative:

- `sae = false` uses exact BM25 and accepts optional BM25 normalization
  overrides;
- `sae = true` encodes query text and searches the merged lexical/model posting
  space owned by that index root. SAE mutation is eventual-only and this query
  reads its progressive lexical/semantic state through one page-native scorer.

Model indexes reject BM25-only query overrides instead of silently ignoring
them. Their normalization, atom weighting, and scoring profile come from the
validated model checkout.

## Readiness

```sql
SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT ii42_index_options('docs_search_idx'::regclass);
```

`query_ready` is the application gate. A model index also requires a valid
manifest, available runtime, and active relation-owned unified posting payload.

## Visibility

Each SAE root stores one COW document/version authority and one merged
lexical/model posting space. It does not store an exact-BM25 copy. Public query
results are joined to the source relation by TID before returning, so committed
deletes are hidden before VACUUM retirement converges. `VACUUM` and bounded
maintenance publish descendant state through one checked root.

## Lifecycle

```sql
SELECT ii42_index_maintain('docs_search_idx'::regclass);
SELECT ii42_index_drop('docs_search_idx'::regclass);
```

There is no corpus-generation query API. Corpus encoding is an index build or
rebuild stage, and applications never publish semantic bytes independently.
