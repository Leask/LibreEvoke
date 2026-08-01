# Architecture And Design

> This document describes the currently implemented convergent v3 storage
> format. Its detailed invariants and remaining beta-closure ledger are
> [Convergent Segmented Index Design](convergent-segmented-index-design.md)
> and
> [Convergent Segmented Index Implementation Plan](convergent-segmented-index-implementation-plan.md).
> Unchecked future items in that ledger are not runtime claims.

II-42 is one PostgreSQL inverted-index access method with two build modes:

- `sae = false`: exact BM25;
- `sae = true`: one merged lexical/model posting space in the same index.

Both modes have the same SQL API and PostgreSQL lifecycle.
SAE mutation is eventual-only; pure BM25 retains realtime, eventual, and
manual consistency policies.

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

For `sae=true`, the checked read root also binds the canonical validated model
manifest. A model-path, manifest, or artifact change cannot silently pair a new
query encoder with old document postings: status and query execution fail
closed until the index is rebuilt through the same lifecycle.

## Checked V3 Root

The active metapage selects one checked read root:

```text
ii42 index relation
    metapage
      -> one COW manifest/root identity
      -> document/version COW authority
      -> immutable extents and optional exact folds
      -> exact lexical or unified posting pages
      -> one linked active/pending L0
           sae=false: lexical posting map
           sae=true: lexical-pending, semantic-completion,
                     quarantine, and retirement records
```

Only the metapage root switch publishes a new closure. An SAE index does not
retain a second exact-BM25 payload: lexical and model-generated impacts share
one posting namespace and scorer. Mutable SAE rows use the same linked-L0
chronology as lexical evidence; there is no semantic-only journal, sidecar, or
generation. Every immutable object is complete and WAL-protected before the
root switch. Index pages follow PostgreSQL WAL, crash recovery, physical
replication, backup, restore, `REINDEX`, and `DROP INDEX`.

## Page-Native Query State

The index relation is the only durable authority. Ordinary queries pin one
checked root and use fixed-size posting cursors over immutable extents or folds,
plus a query-specific projection of snapshot-visible linked-L0 records:

```text
checked root
    -> document/version authority
    -> term/prefix COW metadata
    -> immutable posting cursors
    -> bounded matching-L0 projection
    -> one accumulator and top-k
```

PostgreSQL shared buffers provide relation-page residency. The shared runtime
may retain an exact-root marker and optional HOT_FOLD residency, but those are
reconstructible accelerators, not correctness state. Losing them can increase
latency but cannot change rows or scores. Query backends retain only bounded
query scratch and never decode or cache an index-sized generation.

Inherited folds, immutable extents, and linked-L0 postings feed one scorer and
one exact top-k selection. Same-transaction reads project the checked linked L0
under their PostgreSQL snapshot; they do not build a complete private unified
cache. The former decoded generation and full-corpus overlay remain differential
test oracles only.

## Build Lifecycle

`CREATE INDEX` and every full rebuild scan the source heap once. Exactly one
builder owns each index mode. The BM25 builder tokenizes rows into an exact
BM25 payload. The SAE compiler encodes each row directly into the merged
posting namespace and emits the COW document authority needed to resolve
physical TIDs. Full builds and rebuilds group consecutive rows into
manifest-bounded inference batches. SAE foreground mutation serializes exact
lexical-pending records without calling the document model; the worker later
encodes bounded completion batches. A build batch preserves heap scan order,
and a completion batch preserves selected document order. Every batch boundary
is also a document boundary, so document identity and posting payloads remain
deterministic.
Publication occurs only after the selected builder validates.

```text
heap row
    -> sae=false: lexical tokenizer -> exact BM25 payload
    -> sae=true:  model compiler -> merged lexical/model posting payload
    -> physical TID/document COW entry
    -> one checked root publish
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
Query encoding always submits one runtime request immediately. It never waits
to form a micro-batch; build batching therefore changes throughput but not
query output or cancellation semantics. A bounded shared worker pool executes
requests concurrently. Per-worker model affinity avoids unnecessary session
reloads, while bounded work stealing prevents starvation. While the full pool
has at least two healthy workers, document work can occupy at most
`worker_count - 1` workers and at most two additional document batches may
wait. This preserves actual execution capacity for online queries instead of
relying on queue deadlines. A one-worker deployment is an explicit serialized
capacity mode and cannot reserve a physical query-execution lane.

## Mutation Lifecycle

`INSERT`, indexed-column `UPDATE`, and `DELETE` enter the existing ii42
maintenance lifecycle. Automatic BM25-only policies may publish exact lexical
source records and tombstones. SAE publishes exact lexical-pending records
first, then
appends matching completion, quarantine, or retirement records during bounded
maintenance. All states use the same relation-owned delta and tombstone stream.
There is no semantic side overlay, journal, identity relation, scheduler, or
generation.

Unflushed SAE mutation batches and refresh intent are transaction-scoped.
Savepoint commit reparents them to the parent transaction; abort and savepoint
rollback discard only work that has not reached relation pages. Once a mutation
record is appended, its physical delta record and debt survive abort as
reclaimable relation state. Heap MVCC keeps aborted, rolled-back, uncommitted,
and prepared tuples invisible, and later compaction removes records without a
live heap tuple. `PRE_COMMIT` and `PRE_PREPARE` may append versioned mutation
records and counter debt, but neither callback may replace a generation.
Descendant publication is post-transaction maintenance, so a later callback failure
cannot publish an aborted heap state and `COMMIT PREPARED` does not depend on
the original backend. Each queued mutation owns a child memory context. A failed
subtransaction removes its list entry and deletes that context immediately, so
a long transaction that repeatedly catches failed multi-row writes cannot
accumulate inactive document copies outside the batch byte limit.

Appending one linked-L0 record changes its data page and the owning metapage in one
PostgreSQL Generic WAL action. The record bytes, L0 frontier, record count,
byte count, and maintenance debt therefore share one LSN. A crash cannot leave
an uncounted physical record ahead of a later committed append. Error cleanup
also restores the caller memory context; if a later row in a mutation batch
fails after earlier rows were appended, subtransaction abort releases every
copied row while retaining only the physically appended, MVCC-filtered debt.

- SAE `eventual`: committed lexical-pending records are queryable immediately
  without foreground model inference. The regular worker appends matching
  semantic completions in bounded batches before it seals or compacts the completed
  eligible prefix, without re-encoding unchanged rows;
- SAE definitions that explicitly request `realtime` or `manual` are rejected.
  Pure BM25 retains all three consistency policies.

Candidate traversal validates TIDs against the active PostgreSQL snapshot, so
committed deletes cannot occupy returned top-k slots before VACUUM.
Automatic-policy `VACUUM` materializes retirements and the worker later
compacts selected immutable intervals. VACUUM holds the root writer barrier
through retirement publication. This orders the retirement before PostgreSQL
can recycle a dead tuple's TID, so a later tuple at the same TID cannot revive
the retired posting. PostgreSQL supplies a deadness callback, so VACUUM visits
the authoritative fixed-depth COW document directory and bounded linked L0. It
does not decode posting payloads or allocate a document-count bitmap; discovery
cost is `O(document slots + bounded L0)`. A physical BM25 fold preserves every
untombstoned TID even when it is not visible to the fold statement;
VACUUM, not a latest snapshot, is the only reclamation authority. Queries
still apply their own PostgreSQL snapshot before replacement-chain
pruning, which preserves old-version visibility for long-running transactions.
Before that VACUUM retirement, an obsolete tuple remains excluded from returned
rows but may still contribute to corpus length and term document frequency.
Convergent status exposes this boundary as
`retirement_statistics = vacuum_convergent`; post-VACUUM scores and rank must
match a fresh `REINDEX` oracle exactly.

An SAE query opens the index with `AccessShareLock`, reads and validates one
coherent metapage root, and retains that relation/snapshot ownership for the
scan. Append-only writers use short publication serialization and advance the
linked-L0 frontier atomically with the metapage. Descendant publication builds
immutable objects first, then revalidates the root/frontiers under the append
lock before one root switch; a mismatch retries rather than mixing roots.

Query encoding returns the runtime-contract signature used by the worker.
Scoring passes that signature into the reader and opens only a checked root
with the same signature while holding the relation lock. A model checkout or
index root change between encoding and scoring
therefore fails closed; the caller may retry the complete query but cannot
score old query atoms against new document postings.

Ordinary semantic readers use page-native cursors and a bounded matching-L0
projection. A transaction that reads its own writes applies the same projection
under its pinned snapshot. Transaction cleanup releases that scratch; no
complete transaction-local index image or separately published visibility
surface exists.

Online eventual maintenance first completes only the eligible semantic prefix.
It then performs one bounded seal, selected-segment compaction, term-local
fold, or reclamation transition. New immutable objects are validated before
one descendant-manifest switch. Concurrent lexical, semantic, quarantine, and
retirement events remain after the worker's captured linked-L0 frontier and
are counted exactly once.

Reader-safe page reuse requires a nonblocking `AccessExclusiveLock` fence,
old-root drainage, and root revalidation. If the fence is unavailable,
maintenance defers or allocates append-only pages; it never stages into an
unfenced retired range. `CREATE INDEX`, `REINDEX`, runtime-contract
invalidation, or corrupt/incomplete state uses the complete heap-scan and
inference path. SAE indexes reject exact-BM25 low-level queries because no
duplicate BM25 payload exists.

## Runtime Ownership

The model checkout supplies its manifest, runtime ABI, atom namespace, and
scoring profile. The index uses `model_path` or the server default
`ii42.sae_model_path`. ONNX sessions are owned by the bounded shared runtime
worker pool; application backends do not load arbitrary server files. Each
worker owns an independent bounded session cache and failure domain. SAE
indexes therefore require `shared_preload_libraries = 'ii42'` and a positive
`ii42.shared_generation_cache_size`.

The session-cache key includes the canonical manifest signature that binds all
runtime artifacts. Replacing a checkout atomically at the same path cannot
reuse a session loaded for the old manifest. A bounded per-worker validation
LRU retains stat identities for up to 16 validated checkouts; an unchanged
identity avoids repeated full-file hashing, while any identity or manifest
change forces complete checksum validation before inference. The worker
revalidates the checkout after inference before releasing output, and session
ownership is matched by PostgreSQL PID and `ProcNumber`, so PID reuse cannot
attach a new worker to an old process-local session.

The durable base posting pages remain in the index relation and PostgreSQL
shared buffers. The shared arena is not a second corpus copy: it stores
runtime queues, exact-root markers, and optional derived residency. Product
backends retain only bounded query workspaces. Losing shared derived state
changes warmup or latency only; durable relation pages remain the score and
result authority.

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
