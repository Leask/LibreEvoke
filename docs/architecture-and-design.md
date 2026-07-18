# Architecture And Design

II-42 is one PostgreSQL inverted-index access method with two build modes:

- `sae = false`: exact BM25;
- `sae = true`: lexical and model-generated semantic postings in one index.

Both modes have the same SQL API and PostgreSQL lifecycle.

## Product Boundary

```sql
CREATE INDEX docs_idx ON docs USING ii42 (body);
CREATE INDEX docs_idx ON docs USING ii42 (body) WITH (sae = true);

SELECT * FROM ii42_search('docs_idx'::regclass, 'query', 20);
SELECT ii42_index_status('docs_idx'::regclass);
SELECT ii42_index_maintain('docs_idx'::regclass);
SELECT ii42_index_drop('docs_idx'::regclass);
```

Applications do not publish corpus generations, maintain semantic sidecars, or
choose a model query function. The index reloptions are the only route
selection authority.

## Physical Generation

An active generation contains:

```text
ii42 index relation
    metapage
      -> one generation manifest and publication id
      -> contiguous lexical pages and ordinal-to-heap-TID map
      -> contiguous semantic pages when sae=true
      -> mutable delta pages and maintenance counters
```

The sections remain contiguous so each scorer can read them efficiently, but
only the metapage manifest makes them visible. Its single switch publishes all
fields atomically. A query cannot combine lexical pages, semantic pages, or a
TID map from different generations. The publication id combines physical file,
cache epoch, and page generation so relation replacement and in-place swaps
remain observable without a sidecar version table. Index pages follow
PostgreSQL WAL, crash recovery, physical replication, backup, restore,
`REINDEX`, and `DROP INDEX`.

## Build Lifecycle

`CREATE INDEX` and every full rebuild scan the source heap once. The normal
BM25 builder tokenizes each row while the semantic builder passes the same row
text through the configured encoder. Publication occurs only after both
builders finish and validate.

```text
heap row
    -> lexical tokenizer -> BM25 posting builder
    -> model encoder     -> semantic posting builder
    -> shared TID ordinal
    -> one generation publish
```

There is no separate corpus-generation lifecycle.

## Query Lifecycle

`ii42_search(...)` reads `sae` from the named index:

1. BM25-only indexes execute exact lexical retrieval.
2. Semantic-enabled indexes encode the query through the validated checkout.
3. The relation-owned semantic scorer returns ranked physical TIDs.
4. The wrapper joins those TIDs to the source heap, filtering committed rows
   deleted since the last eventual rebuild.
5. Results use the same `ii42_result_hit` shape in both modes.

The model route does not call pgvector, VectorChord, or another ANN index.

## Mutation Lifecycle

`INSERT`, indexed-column `UPDATE`, and `DELETE` enter the existing ii42 pending
counter and delta lifecycle. Semantic work does not maintain another overlay,
debt ledger, identity relation, or scheduler.

- `realtime`: transaction completion rebuilds and publishes both payloads;
- `eventual`: the regular worker or `ii42_index_maintain(...)` rebuilds both
  payloads when the ordinary thresholds are due;
- `manual`: only explicit maintenance converges pending changes.

`VACUUM` removes dead TIDs and republishes a coherent generation. `REINDEX`
uses the same complete build path. SAE indexes reject the BM25-only lightweight
fold because it could otherwise publish lexical state without matching
semantic state.

## Runtime Ownership

The model checkout supplies its manifest, runtime ABI, atom namespace, and
scoring profile. The index uses `model_path` or the server default
`ii42.sae_model_path`. ONNX sessions are owned by the bounded shared runtime
service; application backends do not load arbitrary server files.

The checkout is external executable configuration, not corpus state. It must be
present for query encoding and rebuilds, while the encoded corpus payload stays
inside the index relation.

## API Ownership

Fresh installations do not create the retired model-, SAE-, corpus-generation,
or index-model-prefixed API families. Low-level parser and runtime primitives
are implementation details, not another lifecycle contract.

The supported lifecycle surface is intentionally small:

| Concern | Authority |
| --- | --- |
| Route and configuration | index reloptions |
| Corpus content | source heap |
| Lexical and semantic postings | index relation |
| Mutable freshness | normal ii42 pending counters |
| Query | `ii42_search(...)` |
| Readiness | `ii42_index_status(...)` |
| Maintenance | `ii42_index_maintain(...)` |
| Teardown | `ii42_index_drop(...)` or PostgreSQL `DROP INDEX` |

## Failure Policy

The advanced route fails closed when the model checkout, runtime, semantic
payload, or physical index generation is unavailable. It never silently falls
back to BM25 or dense retrieval. `ii42_index_status(...)` reports the blocker
before traffic is admitted.
