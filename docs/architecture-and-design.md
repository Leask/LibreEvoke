# Architecture And Design

II-42 is one PostgreSQL inverted-index access method with two build modes:

- `sae = false`: exact BM25;
- `sae = true`: one merged lexical/model posting space in the same index.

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

For `sae=true`, the active generation also binds the canonical validated model
manifest. A model-path, manifest, or artifact change cannot silently pair a new
query encoder with old document postings: status and query execution fail
closed until the index is rebuilt through the same lifecycle.

## Physical Generation

An active generation contains:

```text
ii42 index relation
    metapage
      -> one generation manifest and publication id
      -> primary section
           BM25: ordinal-to-TID map + exact BM25 payload
           SAE:  ordinal-to-TID identity map only
      -> unified posting pages when sae=true
      -> one relation-owned mutation delta
           sae=false: lexical posting map
           sae=true: complete lexical + semantic posting map
      -> tombstones for deleted or replaced rows
```

The sections remain contiguous so the selected scorer can read them
efficiently, but only the metapage manifest makes them visible. Its single
switch publishes all fields atomically. An SAE generation does not retain a
second exact-BM25 payload: lexical and model-generated impacts are already
compiled into its unified posting map. Mutable SAE rows use the same delta
record as their lexical evidence; there is no semantic-only journal or
generation. The publication id combines physical file, cache epoch, page
generation, page ranges, and generation-contract signature so a reader cannot
attach pages from another generation. Index pages follow
PostgreSQL WAL, crash recovery, physical replication, backup, restore,
`REINDEX`, and `DROP INDEX`.

## Derived Delta Caches

The index relation is the only durable mutation authority. Query acceleration
may derive one immutable cache from its current delta:

```text
sae=false -> LEXICAL_DELTA_CACHE
sae=true  -> UNIFIED_DELTA_CACHE
```

The unified cache contains lexical and semantic postings together, plus
tombstones, rank metadata, and effective corpus statistics. It is keyed by the
exact relation locator, generation, cache epoch, delta extent and counters, and
runtime contract signature. For `sae=true` it exists only in the mandatory
postmaster shared arena; query backends never own a private copy. It has no
WAL, relation, scheduler, or publication generation. Restart and standby
workers rebuild it from replicated relation pages.

Every query requires an exact cache identity after inserts, deletes, or updates.
An older append-only prefix is not an eligible result surface. A cache miss
wakes a targeted worker, waits up to `ii42.sae_delta_cache_wait_timeout`, and
fails closed if the exact cache cannot be published. Foreground queries never
compile the cache or scan the complete base corpus. If arena admission fails,
maintenance compacts the durable delta into a new base generation instead of
retrying an oversized volatile cache indefinitely.

Base and delta postings feed one score accumulator and one exact top-k
selection. The product runtime does not reconstruct or scan every base document
when a delta exists. The former full-corpus overlay is a test-only differential
oracle.

## Build Lifecycle

`CREATE INDEX` and every full rebuild scan the source heap once. Exactly one
builder owns each index mode. The BM25 builder tokenizes rows into an exact
BM25 payload. The SAE compiler encodes each row directly into the merged
posting namespace and emits the identity map needed to resolve document
ordinals. During `CREATE INDEX` and full rebuilds only, it groups consecutive
rows into manifest-bounded inference batches. A batch preserves heap scan
order and flushes before any document boundary, so TID ordinals and posting
payloads are unchanged. Publication occurs only after the selected builder
validates.

```text
heap row
    -> sae=false: lexical tokenizer -> exact BM25 payload
    -> sae=true:  model compiler -> merged lexical/model posting payload
    -> physical TID ordinal
    -> one generation publish
```

There is no separate corpus-generation lifecycle.

## Query Lifecycle

`ii42_search(...)` reads `sae` from the named index:

1. BM25-only indexes execute exact lexical retrieval.
2. Semantic-enabled indexes encode the query through the validated checkout.
3. The relation-owned unified posting scorer returns ranked physical TIDs.
4. The wrapper joins those TIDs to the source heap, filtering committed rows
   deleted since the last eventual rebuild.
5. Results use the same `ii42_result_hit` shape in both modes.

The model route does not call pgvector, VectorChord, or another ANN index.
Query encoding always submits one FIFO runtime request immediately. It never
waits to form a micro-batch; build batching therefore changes throughput but
not query output or cancellation semantics. At most two document batches may
wait in the shared runtime queue. This applies backpressure to concurrent
builds and write-heavy ingestion before they can occupy all bounded queue slots
ahead of online queries.

## Mutation Lifecycle

`INSERT`, indexed-column `UPDATE`, and `DELETE` enter the existing ii42
maintenance lifecycle. Automatic BM25-only policies may publish exact lexical
source records and tombstones. Automatic semantic-enabled policies publish one
complete lexical-plus-semantic posting record into the same relation-owned
delta and use the same tombstone stream. There is no semantic side overlay,
journal, identity relation, scheduler, or generation.

SAE write debt and refresh intent are transaction-scoped. Top-level aborts
discard both, while savepoint commit reparents them to the parent transaction
and savepoint rollback discards them. A complete generation can publish only
during top-level pre-commit, so it cannot encode rolled-back heap rows.

- `realtime`: a changed semantic-enabled row is compiled atomically and
  transaction completion publishes or compacts the unified generation;
- `eventual`: committed complete unified records are queryable immediately and
  the regular worker later compacts them at the count threshold without
  re-encoding unchanged rows;
- `manual`: like manual BM25, writes mark the base stale without a queryable
  delta and only explicit maintenance rebuilds it.

Candidate traversal validates TIDs against the active PostgreSQL snapshot, so
committed deletes cannot occupy returned top-k slots before VACUUM.
Automatic-policy `VACUUM` materializes tombstones and the selected policy later
compacts a coherent generation. VACUUM reads only the ordinal-to-TID identity
prefix and tombstone IDs; it does not decode posting payloads or allocate a
document-count bitmap. Online eventual rebuilds stage both physical sections
together, carry complete concurrent delta/tombstone tails, reuse retired front
pages when safe, and truncate obsolete tails. A healthy compatible SAE
generation is compacted from its persisted document rows plus unified delta;
the active snapshot is used only for TID visibility. Corpus-level lexical IDF,
semantic budget, head, rank, and inverted structures are then recomputed from
those rows. `CREATE INDEX`, `REINDEX`, runtime-contract invalidation, or
corrupt/incomplete state uses the complete heap-scan and inference path. SAE
indexes reject exact-BM25 low-level queries because no duplicate BM25 payload
exists.

## Runtime Ownership

The model checkout supplies its manifest, runtime ABI, atom namespace, and
scoring profile. The index uses `model_path` or the server default
`ii42.sae_model_path`. ONNX sessions are owned by the bounded shared runtime
service; application backends do not load arbitrary server files. SAE indexes
therefore require `shared_preload_libraries = 'ii42'` and a positive
`ii42.shared_generation_cache_size`.

The durable base posting pages remain in the index relation and PostgreSQL
shared buffers. The shared arena is not a second corpus copy: it stores
volatile warm-state metadata and mutable compiled delta caches. Product
backends retain only bounded query workspaces.

The checkout is external executable configuration, not corpus state. It must be
present for query encoding and rebuilds, while the encoded corpus payload stays
inside the index relation.

## API Ownership

Low-level parser and runtime primitives are implementation details, not
another lifecycle contract.

The supported lifecycle surface is intentionally small:

| Concern | Authority |
| --- | --- |
| Route and configuration | index reloptions |
| Corpus content | source heap |
| Exact BM25 or unified postings | index relation |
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
