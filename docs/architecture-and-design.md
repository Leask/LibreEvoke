# Architecture and Design

`ii42` is a PostgreSQL-native inverted-index product. It supports the original
BM25 route and a model-backed route in which one encoder emits a unified sparse
posting vector. Model-backed search does not call pgvector, VectorChord, or a
second ANN index at query time.

## Product Boundary

The public model-backed query is:

```sql
SELECT *
FROM ii42_model_search(index_name, query_text, k, doc_tids);
```

All atom-level, generation-level, mutable, payload, and runtime functions are
support, operations, or diagnostic boundaries. Product code must not select a
different scorer based on deployment mode.

```text
query text
    -> shared model runtime
    -> unified query atoms
    -> immutable semantic base
       + relation-owned semantic delta
       - logical tombstones
    -> one score and rank surface
    -> ledger-validated stable ID
    -> current heap TID from the indexed source table
```

## Logical Components

### BM25 core

`src/ii42_core.c`, `src/ii42_query.c`, and `src/ii42_text.c` implement lexical
statistics, postings, scoring, and text processing. Existing BM25 APIs remain
stable and do not depend on the model runtime.

### Stable storage

`src/ii42_storage.c` owns the stable little-endian payload used by the SQL
`ii42_index` type and by the index relation. Stored lexical state includes the
term frequency, document length, and document frequency needed for exact
mutable maintenance.

### PostgreSQL access method

`src/ii42_am.c` owns `CREATE INDEX USING ii42`, relation pages, WAL-safe
mutable state, maintenance locks, VACUUM callbacks, model-delta pages, and
operator health. Mutable semantic delta bytes use the same relation lifecycle
as the lexical index.

### Model runtime and scorer

`src/ii42_p2_runtime.c` and the runtime code in
`src/ii42_sae_blockmax.c` implement text encoding and unified sparse scoring.
ONNX sessions belong to the bounded shared runtime service. Ordinary query
backends do not open arbitrary model files or create model sessions.

Both generation-backed and relation-page-backed EATMH002 payloads use one
fanout-bounded candidate algorithm. Per-query scorer workspace is proportional
to the atom space, decoded head postings, and distinct candidates, not the
total corpus document count.

## State Authorities

Each state has one authority. Copies are either query materializations or
explicit compatibility fallbacks.

| State | Authority | Derived copy |
| --- | --- | --- |
| Document content | Source heap row | Encoded posting payload |
| Stable document identity | `document_id_column` plus identity ledger | Current source-table heap TID returned by search |
| Unfinished semantic work | WAL-backed semantic debt ledger | Worker queue request |
| Mutable semantic operation | SQL overlay row keyed by stable ID | Relation model-delta payload |
| Normal mutable scoring payload | ii42 relation model-delta pages | Generation fallback |
| Immutable semantic base | Active generation row | Shared resident generation |
| Model artifacts | Registered, digest-validated checkout | Shared runtime session |

The SQL overlay is not a second search engine. It is the logical mutation and
tombstone authority from which maintenance publishes the relation payload.
The generation-table semantic delta is not a second normal scorer. It is a
signed rebuild/REINDEX fallback and is republished into the relation.

## Mutable Product Contract

`ii42_model_mutable_contract_status(...)` is the single catalog-level contract
authority used by deployment readiness and the public query. Any mutable-only
reloption, including an overlay/debt/identity relation, stable-ID column, or
semantic-maintenance setting, requests the complete mutable lifecycle. A
partial configuration never falls back to immutable search.

A mutable product index requires:

- overlay, debt, and identity relations created with the supported column and
  immediate unique-key contracts;
- an indexed source-table `document_id_column` that is `NOT NULL` and protected
  by a valid, immediate, one-key unique index;
- resolvable source and sidecar relations;
- one current identity row per visible stable document ID.

The contract check reads PostgreSQL catalogs, not corpus rows. It is strict on
shape so an accidentally reused or hand-written sidecar cannot report ready and
fail later in the scorer.

## Write Lifecycle

```text
INSERT / UPDATE / DELETE
    -> physical index mutation marker
    -> stable identity transition
    -> WAL-backed semantic debt
    -> shared runtime encoding
    -> SQL overlay delta or tombstone
    -> signed EATMH002 payload
    -> relation model-delta publish
    -> compatibility generation publish
```

Important rules:

- the source row and stable document ID remain the content authority;
- an update supersedes the old heap TID before publishing the replacement;
- a delete remains a tombstone until compaction folds it into a new base;
- failed encoding keeps the previous complete generation queryable;
- retry is bounded and delayed, not an unbounded foreground loop;
- publication is signature- and record-count-fenced;
- only maintenance owns delta publication and generation retirement.

Index teardown uses `ii42_model_drop_index(...)`. It performs PostgreSQL's
normal blocking index drop, then atomically removes rows owned by the old index
OID from shared overlay, debt, and identity relations and deletes the derived
semantic-delta generation. The immutable base generation is retained because
generation tables can be shared and operators may need rollback. Missing
sidecar relations are tolerated during recovery; a cleanup permission or
execution failure rolls the entire transaction, including the index drop,
back. Operators must serialize teardown with other schema DDL on that index.
Plain `DROP INDEX` removes relation storage but is not a complete model-index
teardown because PostgreSQL cannot infer ownership from reloption text.

## Read Lifecycle

1. `ii42_model_search` validates the index/model contract.
2. The shared runtime service encodes query text once.
3. The immutable base generation produces candidates and exact sparse scores.
4. If an overlay delta exists, the scorer first reads the matching relation
   model-delta directly from PostgreSQL pages.
5. If relation pages are temporarily absent during REINDEX or rebuild, only a
   current signature-fenced generation fallback may be used.
6. Tombstones and replacement keys suppress stale base rows.
7. Base and delta rows are merged on stable document ID and ranked once.
8. The public wrapper requires a current ledger row, then resolves the stable
   ID against the indexed source table to return its current heap TID. This
   remains correct across HOT and non-indexed-column updates that do not need
   semantic re-encoding.

The status functions may perform full payload validation. The ordinary query
path validates metadata and lazily validates pages as it reads them; it does
not run a full payload audit before every query.

## Consistency

`realtime` fails closed while semantic debt or a required materialization is
not current. `eventual` may serve the last complete base when no valid delta
materialization exists and wakes maintenance. It must still use a current
fallback during the bounded REINDEX window when one exists.

No mode may treat a partial, stale-signature, or wrong-record-count payload as
valid.

## Loading and Upgrade Contract

- Model and generation publication are hot operations.
- The shared worker owns model sessions and bounded request queues.
- Queue waits remain interruptible by PostgreSQL cancellation and
  `statement_timeout`; the service does not maintain a second private timeout.
- Shared generation memory should hold hot immutable bases; cold or exceptional
  fallback reads may attach a validated generation in one backend.
- Shared residency is a latency optimization and observability signal, not a
  correctness prerequisite for a current signature-fenced generation.
- A failed model/session replacement is atomic and cannot evict a healthy
  entry.
- An extension dylib upgrade is not hot when `ii42` is in
  `shared_preload_libraries`; PostgreSQL must restart before using the new SQL
  version.
- SQL changes require a reviewed extension upgrade script.

## Security Contract

- Product callers use `ii42_model_search`; arbitrary server-local model paths
  remain superuser-only.
- Raw relation payload reads require `SELECT` on the indexed table.
- Payload publication and clearing require index ownership.
- A mutable product reader needs `USAGE` on the application schema and
  `SELECT` on the source, generation, overlay, debt, and identity relations.
- The extension schema must not be writable by untrusted roles.
- Dynamic relation names come from validated index reloptions and are rendered
  as relation identities, never concatenated from query text.

## Performance Contract

Candidate generation is bounded by query atoms times `impact_head_size`.
Candidate deduplication and score rows are candidate-sized. Atom weights are
atom-space-sized for O(1) score lookup. No EATMH query path retains arrays
sized by total corpus documents.

Exact reranking still scans every posting term of every generated candidate.
This preserves score parity but can dominate very large corpora. Existing MS
MARCO evidence has about 850,753 candidates and 71 million rerank document
terms per query, with about 397 ms mean lookup. This is an explicit scaling
limit, not a memory leak or a CRUD correctness defect. Corpus-specific SLOs
must constrain candidate fanout, document posting length, and shared resident
capacity.

## Design Rules

- one public model query entrypoint;
- one shared model runtime;
- one mutation/debt/identity lifecycle;
- one catalog-level mutable contract shared by readiness and search;
- mutable public search requires the current identity ledger and fails closed
  when identity is unavailable;
- the source table, not a cached ledger TID, is the authority for the current
  physical row version;
- one candidate and exact sparse scorer for resident and page-backed payloads;
- no caller-local model sessions in the product path;
- no second ANN index hidden behind model search;
- no dataset-specific product branches;
- no query-time full payload audit;
- no corpus-sized retained query workspace;
- `doc_tids` is an ordinal-aligned visibility map, not an arbitrary candidate
  list;
- write-side work may be more expensive to protect read stability;
- model-backed teardown uses `ii42_model_drop_index(...)`, not plain
  `DROP INDEX`;
- compatibility paths must be narrow, observable, and removable.

## Remaining Product Limits

1. The immutable semantic base is still generation-backed rather than stored
   in the ii42 relation. This is one logical index, but not yet one physical
   storage implementation for every semantic byte.
2. Full generation rotation uses conservative source locking. Online snapshot
   plus catch-up publication is required if long source-write pauses are not
   acceptable.
3. Large-corpus exact rerank needs corpus-specific capacity and latency gates.
4. Multi-hour or multi-day mixed load remains required before a general
   production SLO or leak-free lifetime claim.

These limits should be addressed inside the existing lifecycle. They are not
justification for another query API, another mutable sidecar, or a parallel
scorer.
