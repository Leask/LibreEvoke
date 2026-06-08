# II-42 A200 Mutable Hybrid Index Plan

Date: 2026-06-08

## Purpose

This document defines the mutable maintenance direction for the II-42
BM25+SAE product path.

The goal is not a second model-specific scheduler and not a sidecar semantic
service. The goal is a real maintainable PostgreSQL index:

```text
table DML
    -> ii42 index AM
    -> lexical BM25 postings + semantic SAE atom postings
    -> same consistency policy
    -> same stale/debt accounting
    -> same maintenance workers
    -> one query path and one final ranking surface
```

The product target remains:

```text
string query -> built-in text-to-atoms encoder -> unified BM25+SAE sparse index
```

The important A200 decision is that semantic mutable maintenance must be an
extension of the existing ii42/BM25 index lifecycle, not a parallel lifecycle.

## Core Decision

Model-backed BM25+SAE indexes should use the same index strategies that normal
ii42 BM25 indexes already use:

- same `CREATE INDEX USING ii42` surface;
- same `consistency` options;
- same stale/debt metadata;
- same maintenance worker limit and priority rules;
- same `auto_preload` direction;
- same query-time tolerance for eventual freshness debt;
- same operator status and maintenance entrypoints where possible.

SAE adds semantic encoding and atom postings, but those are index payload
features, not a separate scheduling system.

## Current Implementation Status

Current milestone: `A200f bridge`

Implemented on 2026-06-08:

- `ii42_model_mutable_maintenance_contract()`;
- `ii42_model_mutable_maintenance_status(index_name regclass)`;
- `ii42_model_mutable_overlay_create_table(schema_name, table_name)`;
- `ii42_model_mutable_delta_upsert(...)`;
- `ii42_model_mutable_tombstone(...)`;
- `ii42_model_mutable_overlay_status(overlay_table, index_name)`;
- `ii42_model_semantic_debt_create_table(schema_name, table_name)`;
- `ii42_model_semantic_debt_record(...)`;
- `ii42_model_semantic_debt_resolve(...)`;
- `ii42_model_semantic_debt_status(debt_table, index_name)`;
- `ii42_model_semantic_maintenance_plan(index_name)`;
- `ii42_model_semantic_debt_maintain(index_name, max_rows)`;
- `ii42_model_mutable_query_atoms(...)`;
- `ii42_model_mutable_query_text(...)`;
- `semantic_overlay_table`, `semantic_debt_table`,
  `semantic_maintenance_max_rows`, `auto_rebuild_semantic_pending_docs`, and
  `auto_rebuild_semantic_delta_bytes` ii42 index reloptions;
- A150 smoke coverage for contract/status, configured reloptions, base-only
  query, delta-only query, base+delta merge, tombstone skip, text-query overlay
  parity, semantic debt recording, semantic debt resolution, and debt status
  aggregation, direct semantic debt maintenance, and `ii42_index_maintain_due`
  semantic debt consumption;
- A200e smoke coverage for semantic maintenance threshold planning,
  reloption-derived worker batch sizing, WAL-backed overlay/debt table checks,
  delete/VACUUM safety, and failure-safe encode handling.
- A200f smoke coverage for configured foreground semantic-debt recording through
  index reloptions, mutable compaction planning, and retired-generation
  overlay/debt finalization that refuses to clear the active generation.

A200f deliberately still does not change physical index pages. It uses
relation-owned SQL overlay/debt tables to validate mutable query semantics, debt
accounting, status aggregation, worker-facing semantic debt consumption,
configured foreground DML bridge behavior, and retired-generation cleanup before
native semantic page storage.

Verified A200e/A200f properties:

- no independent SAE scheduler is introduced;
- `eventual` is recommended for large model-backed indexes but is not a hidden
  default;
- lexical and semantic postings share one whole-index consistency policy;
- existing `ii42_index_details(...)` remains the lexical debt source;
- semantic debt can be attached through `semantic_debt_table` and reports
  pending encode/replace/delete rows, failed rows, pending bytes, and latest
  encode error;
- base generation and semantic delta overlay can be queried through one
  model-backed ranking surface;
- configured mutable query wrappers resolve `semantic_overlay_table` from index
  reloptions;
- pending semantic debt can be consumed with `FOR UPDATE SKIP LOCKED` by the
  same due-helper/worker lifecycle;
- the C background worker falls back to the SQL due helper when no lexical
  maintenance candidate is maintained, so semantic-only debt can converge
  without a separate scheduler;
- tombstones suppress base candidates before final top-k ranking.
- semantic maintenance thresholds are index reloptions and are reported through
  `ii42_model_semantic_maintenance_plan(...)`;
- pending semantic debt is always eligible for convergence, while threshold
  pressure separately marks urgent/compaction due state;
- failed semantic encoding resolves debt to `failed` without publishing a delta;
- overlay and debt tables created by the helpers are WAL-backed permanent tables;
- delete tombstones survive `VACUUM` until future compaction removes them.
- foreground DML-facing code can record semantic debt through
  `ii42_model_semantic_debt_record_index(...)` without hard-coding the ledger
  table;
- `ii42_model_mutable_compaction_plan(...)` reports active-generation compaction
  readiness and makes clear that rebuilt generation publish is still required;
- `ii42_model_mutable_compaction_finalize(...)` can remove retired-generation
  overlay/debt rows after a generation switch, and refuses to clear active rows.

Next implementation target: native semantic page storage and compaction inside
the index AM.

## Consistency Semantics

The model-backed index must not silently change PostgreSQL index semantics.
`eventual` should be recommended for large BM25+SAE workloads, but it should not
be made the hidden default without a separate explicit decision.

### `manual`

`manual` means the index can accumulate freshness debt until an explicit
maintenance call or rebuild.

Recommended use:

- offline builds;
- controlled test fixtures;
- bulk load followed by explicit publish;
- deployments where operators want full control over semantic refresh timing.

Behavior:

- foreground DML records debt;
- query uses the last valid index state plus any allowed visible delta;
- no automatic semantic rebuild is required;
- status must clearly expose lexical and semantic debt.

### `eventual`

`eventual` is the recommended production mode for large knowledge-base and RAG
workloads.

Behavior:

- foreground DML should stay lightweight;
- BM25 lexical delta can follow the existing eventual delta path;
- semantic documents that need encoding are recorded as semantic debt;
- background workers encode/build/compact when thresholds and worker slots allow;
- queries keep using the last valid base plus visible delta;
- maintenance failure never invalidates the previous generation.

Important semantic point:

If a newly inserted row has BM25 delta but no encoded SAE atoms yet, the index is
freshness-debt state. That is acceptable only under `eventual` or `manual`.
Status and diagnostics must show that semantic coverage is not caught up.

### `realtime`

`realtime` is only correct if foreground writes can complete every required
index component:

- BM25 token postings;
- text normalization/tokenization;
- model encoder execution;
- SAE atom postings;
- metadata/stat updates.

That is likely too expensive for real model-backed indexes. If supported, it
should be explicitly documented as high-cost and should fail loudly when the
model runtime cannot execute synchronously. It must not degrade into "BM25 is
fresh but SAE is eventual" while still claiming realtime hybrid semantics.

## Physical Model

The mutable hybrid index should be represented as one logical ii42 index with
multiple internal posting sources.

```text
ii42 index relation
    meta page
        consistency
        model/runtime/scoring ids
        active base generation/segment
        pending lexical debt
        pending semantic debt
        tombstone/deletion debt
        stale flags
    base segment
        immutable BM25 postings
        immutable SAE atom postings
        doc identity map
        blockmax / upper-bound metadata
    delta segment
        append-only BM25 postings
        append-only SAE atom postings when available
        pending encode doc refs when not available
    tombstone segment
        deleted/replaced doc identities
```

The current read-only EATMH generation is a useful base-segment prototype. A200
should evolve it into an index-owned segment rather than keeping it forever as a
fully detached sidecar.

## Term Namespace

BM25 tokens and SAE atoms should share a single sparse-posting abstraction but
must keep explicit namespaces.

Recommended representation:

```text
term_key = (source_kind, term_id)

source_kind:
    lexical_bm25
    semantic_sae
```

This avoids accidental collisions while allowing the query path to traverse both
types through the same accumulator and blockmax machinery.

## Document Identity

The current read-only generation uses dense `doc_ord` ordering. Mutable indexes
need a stable identity layer.

Recommended layers:

- `doc_key`: stable logical document key when configured, otherwise heap TID
  generation identity;
- `doc_seq`: monotonically assigned internal document sequence;
- `base_doc_ord`: compact ordinal inside a base segment;
- `delta_doc_seq`: global sequence id for delta documents;
- `heap_tid`: current heap tuple reference for visibility checks.

Queries should never assume that a base `doc_ord` alone is stable across
compactions. The final result path should map candidates back through the
document identity map and then apply heap/MVCC visibility.

## Write Path

Foreground writes should follow the existing ii42 index AM flow as much as
possible.

### Insert

1. Existing index AM extracts lexical fields.
2. Lexical postings follow the configured consistency policy.
3. If the index has a model configuration:
   - `manual` and `eventual`: record semantic encode debt;
   - `realtime`: synchronously encode and write semantic postings, or fail if
     runtime is unavailable.
4. Update pending counters:
   - lexical delta records/bytes;
   - semantic pending docs;
   - semantic pending bytes estimate;
   - stale flags when thresholds are crossed.
5. Wake the same existing maintenance machinery when policy says it is due.

### Update

Updates are delete + insert from index-maintenance perspective.

Important optimization:

- if indexed lexical fields and model input text are unchanged, skip semantic
  encode debt;
- if only non-indexed fields change, do not mark semantic postings stale;
- if text changes, tombstone old identity and add new semantic debt.

### Delete

Delete should not rewrite base postings immediately.

1. Record tombstone/deletion debt.
2. Update pending delete counters.
3. Query-time visibility/tombstone filters skip deleted candidates.
4. Compaction removes old postings when worker rebuilds the segment.

## Query Path

The query path should not be Python-style late fusion. It should be one sparse
retrieval path:

```text
query text
    -> lexical query terms
    -> query SAE atoms
    -> unified query term list
    -> base postings + delta postings
    -> one accumulator
    -> one score
    -> top-k
```

Expected score components:

- BM25 contribution;
- SAE atom impact contribution;
- source-specific normalization from scoring artifact;
- query-level BM25/SAE scale if the promoted model supplies one;
- freshness diagnostics.

The SQL-visible result should expose enough diagnostics to distinguish:

- lexical-only hit;
- semantic-only hit;
- mixed hit;
- base hit;
- delta hit;
- skipped tombstone;
- semantic freshness debt.

## Maintenance Path

A200 should reuse the current ii42 maintenance worker design.

The worker should:

1. discover due ii42 indexes using the existing stale/debt mechanism;
2. prioritize hot/stale/debt indexes with the existing worker policy;
3. acquire one index maintenance lock;
4. load current base segment and pending delta/tombstone state;
5. encode semantic pending documents if needed;
6. build or compact the next base segment;
7. validate generation/segment metadata;
8. publish the new active segment atomically;
9. preserve the previous active segment until no backend references it;
10. clear or reduce debt counters;
11. release the worker slot.

No separate SAE scheduler should be introduced. If semantic encoding needs
batching or runtime-specific behavior, that should be a phase inside the same
maintenance worker pipeline.

## Debt And Thresholds

Existing BM25 debt metrics should stay, and semantic-specific debt should be
added as additional fields.

Recommended metadata:

- `pending_write_tuples`;
- `pending_delete_tuples`;
- `delta_record_count`;
- `delta_bytes`;
- `pending_semantic_encode_tuples`;
- `pending_semantic_encode_bytes_estimate`;
- `semantic_delta_bytes`;
- `semantic_tombstone_tuples`;
- `semantic_stale`;
- `last_semantic_generation_id`;
- `last_semantic_encode_error`;

Recommended thresholds:

- reuse existing `auto_rebuild_delta_bytes`;
- add `auto_rebuild_semantic_delta_bytes`;
- add `auto_rebuild_semantic_pending_docs`;
- keep global worker launch/timer/limit semantics unchanged.

If these new thresholds are omitted, they should default to values derived from
existing rebuild thresholds rather than inventing a separate policy.

## Encoding Timing

Semantic encoding is the only new expensive phase.

Recommended policy:

- build time: encode all rows as part of normal index build;
- `eventual` insert/update: queue semantic debt, do not block foreground writes;
- `manual` insert/update: queue semantic debt only;
- `realtime`: synchronous encode only if explicitly configured and runtime is
  ready;
- compaction: batch encode pending docs before building the new segment.

The encoder runtime must be model-swappable. The mutable maintenance path should
call the same model runtime boundary used by:

- `ii42_model_encode_text(...)`;
- runtime-backed generation build workers;
- future promoted ONNX artifact execution.

## WAL, MVCC, And Crash Recovery

This is where A200 must be stricter than the current SQL-side generation
prototype.

Required properties:

- foreground DML writes must be crash-safe;
- semantic debt records must survive restart;
- a partially built new segment must not replace the previous active segment;
- publishing a new active segment must be atomic;
- old active segments must remain readable by existing backends;
- tombstones must be respected until compaction removes dead postings;
- uncommitted writers must not cause maintenance to publish an invalid snapshot.

This aligns with the current BM25 maintenance design where stale indexes remain
queryable and workers catch up asynchronously.

## Relation To Current A190 Generation Builder

A190d is useful but not the final mutable model.

Current A190d:

- creates a persistent staging atom table;
- processes source rows in chunks;
- publishes a read-only generation;
- uses job-level advisory locking to skip duplicate workers;
- records batch-control, failure, and cleanup policy metadata;
- supports explicit cleanup.

A200 should reuse the lessons:

- chunked work;
- explicit lifecycle state;
- failure-safe publish;
- cleanup metadata.

But A200 should move from a SQL-side generation builder toward index-owned
mutable state and the existing ii42 maintenance worker.

## API And Reloptions

Model-backed mutable indexes should keep using the normal ii42 reloption
surface.

Existing options to reuse:

- `consistency`;
- `auto_preload`;
- existing rebuild thresholds;
- existing maintenance worker/timer GUCs;
- model metadata reloptions:
  - `model`;
  - `model_path`;
  - `atom_space`;
  - `scoring_profile`.

Potential new reloptions:

- `semantic_consistency` should be avoided unless absolutely necessary, because
  it splits the mental model. Prefer one `consistency` for the whole hybrid
  index.
- `semantic_encode_policy` may be useful only for explicit realtime/manual
  edge cases.
- `auto_rebuild_semantic_pending_docs`;
- `auto_rebuild_semantic_delta_bytes`;
- `semantic_delta_max_rows`;
- `semantic_tombstone_ratio`.

Recommendation:

Start with minimal semantic thresholds and inherit as much as possible from
existing BM25 options.

## Status And Diagnostics

The status API must make freshness visible.

Required fields:

- lexical freshness status;
- semantic freshness status;
- pending lexical writes/deletes;
- pending semantic encode docs;
- pending semantic delta bytes;
- tombstone count/ratio;
- active base generation/segment id;
- latest maintenance worker attempt;
- latest encode error;
- latest publish error;
- whether query results include delta overlay.

The user-facing message should be clear:

```text
index is queryable, semantic postings are 4,210 docs behind
```

instead of a vague stale flag.

## Testing Plan

### Unit / Smoke

- create model-backed index with `manual`, insert rows, verify debt counters;
- create model-backed index with `eventual`, insert rows, verify worker due
  state;
- update indexed text, verify old identity tombstone and new semantic debt;
- update non-indexed column, verify no semantic debt;
- delete row, verify tombstone and query skip;
- crash-safe publish simulation: failed segment does not replace old segment.

### Query Correctness

- base-only query;
- delta-only query;
- base + delta query;
- tombstoned base doc skipped;
- semantic pending doc appears only under documented eventual semantics;
- BM25-only hit, SAE-only hit, mixed hit diagnostics.

### Maintenance

- worker compacts semantic delta into new base;
- worker respects existing global worker limit;
- hot/stale priority is preserved;
- failed encode marks error but keeps old base active;
- cleanup removes old segments only after safe reference release.

### Performance

- foreground insert/update latency under `eventual`;
- query latency with growing semantic delta;
- query latency before/after compaction;
- maintenance throughput;
- memory resident size;
- preload latency;
- WAL volume.

## Milestone Breakdown

### A200a: Design And Metadata

Status: implemented.

Completed:

- finalized the A200 design;
- added `ii42_model_mutable_maintenance_contract()`;
- added `ii42_model_mutable_maintenance_status(index)`;
- added smoke tests for no separate scheduler, no hidden default, unified
  consistency, and lexical-debt source wiring.

Still deferred to native semantic page storage:

- physical semantic debt counters in index metadata;
- semantic debt updates from index AM DML paths;
- native storage of worker-processed semantic debt.

### A200b: Prototype Delta Overlay

Status: implemented.

- use the existing read-only generation as base;
- add a small semantic delta overlay table/payload;
- query base + delta through one model-backed query function;
- validate scoring and tombstone semantics.

Implemented SQL surface:

- `ii42_model_mutable_overlay_create_table(...)`;
- `ii42_model_mutable_delta_upsert(...)`;
- `ii42_model_mutable_tombstone(...)`;
- `ii42_model_mutable_overlay_status(...)`;
- `ii42_model_mutable_query_atoms(...)`;
- `ii42_model_mutable_query_text(...)`.

A200b is intentionally an overlay prototype. It is safe for correctness
validation and operator diagnostics, but it does not yet make foreground DML
write semantic debt into native ii42 index metadata.

### A200c: Semantic Debt Ledger

Status: implemented.

- add `semantic_overlay_table` and `semantic_debt_table` reloptions;
- create an index-owned semantic debt ledger keyed by
  `(index_oid, generation_id, doc_key)`;
- record pending `encode`, `replace`, and `delete` debt without foreground
  semantic encoding;
- resolve debt to `encoded`, `failed`, or `cleared`;
- expose debt through `ii42_model_mutable_maintenance_status(index)`;
- let configured mutable query wrappers resolve the overlay table from index
  reloptions.

A200c is the SQL and control-plane contract for semantic debt. It still does
not mutate native index pages from foreground DML and does not launch workers by
itself.

### A200d: Maintenance Worker Integration

Status: implemented as worker-facing SQL overlay/debt processing.

- process pending semantic debt through `ii42_model_semantic_debt_maintain`;
- use `FOR UPDATE SKIP LOCKED` so parallel workers skip rows already claimed by
  another worker;
- encode pending documents through the configured model runtime;
- publish encoded rows into the SQL semantic delta overlay;
- turn delete debt into tombstones;
- resolve debt to `encoded`, `cleared`, or `failed`;
- call semantic maintain from `ii42_index_maintain_due`;
- let the C background worker fall back to the SQL due helper for semantic-only
  debt when lexical C maintenance did not maintain an index.

A200d still does not make foreground DML hooks write semantic debt directly into
native index pages. A200f adds the configured SQL bridge; physical page
integration remains future native-storage work.

### A200e: Production Hardening

Status: implemented as worker-facing hardening for the SQL overlay/debt path.

- add semantic maintenance reloptions:
  `semantic_maintenance_max_rows`,
  `auto_rebuild_semantic_pending_docs`, and
  `auto_rebuild_semantic_delta_bytes`;
- expose `ii42_model_semantic_maintenance_plan(index)` with due, urgent,
  compaction, batch-size, threshold, WAL-backed table, and failure-safety
  diagnostics;
- make `ii42_model_semantic_debt_maintain(index)` derive batch size from the
  index plan when no explicit `max_rows` is passed;
- keep `ii42_index_maintain_due(...)` on the same ii42 lifecycle while using the
  configured semantic batch plan;
- add smoke coverage for threshold due, direct maintain with derived batch size,
  failure-safe encode handling, delete tombstones, and `VACUUM` safety.

A200e is still not native semantic page storage. It hardens the contract that
the native implementation must preserve.

### A200f: Configured Bridge And Compaction Finalizer

- add a configured foreground debt bridge:
  `ii42_model_semantic_debt_record_index(...)`;
- add `ii42_model_mutable_compaction_plan(...)` to expose whether semantic debt
  has converged and whether overlay/tombstones require a rebuilt generation;
- add `ii42_model_mutable_compaction_finalize(...)` to clear retired-generation
  SQL overlay/debt rows only after the active generation has moved forward;
- keep active-generation compaction conservative: SQL helpers do not pretend to
  merge base+delta into native pages.

### Next: Native Semantic Page Storage And Compaction

- attach foreground DML hooks to record semantic debt automatically;
- compact SQL overlay/debt into native index-AM storage or a durable generation
  publish path;
- add crash, WAL, long-running backend cache, and large-corpus latency tests.

## Non-Goals For A200

- Do not introduce an independent SAE scheduler.
- Do not force `eventual` as hidden default yet.
- Do not make realtime silently degrade to partial hybrid indexing.
- Do not claim dense-removal product readiness from maintenance work alone.
- Do not optimize model training here; this is an index maintenance design.

## Open Questions

- Should model-backed `realtime` be disabled until synchronous encoding is
  proven acceptable?
- Should semantic pending docs be query-visible as BM25-only candidates under
  `eventual`, or should hybrid query explicitly mark them as semantically
  missing?
- What is the first acceptable semantic lag budget for production RAG
  workloads?
- Should base segment and delta segment share one physical relation from the
  first native implementation, or can A200b use a relation-owned sidecar while
  preserving the single scheduler/worker semantics?
- How much semantic encode batching can run inside PostgreSQL workers before an
  external controlled builder becomes operationally safer?
