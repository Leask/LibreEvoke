# Reliable Maintenance, Preload, and Root Publication

This document records the current convergent-v3 maintenance and warmup
contract. [Architecture And Design](architecture-and-design.md) and
[Index Policy](index-policy.md) remain the normative behavior references.

## Product Invariants

Every current BM25 or SAE index has one relation-owned search authority:

- one checked metapage selects one COW manifest root;
- immutable segments, folds, document versions, and linked L0 are PostgreSQL
  relation pages covered by WAL;
- lexical and semantic postings share the same root, mutation log,
  publication point, rollback boundary, and maintenance selector;
- ordinary queries read that root and snapshot-visible linked L0 through
  PostgreSQL shared buffers;
- preload and HOT_FOLD state are disposable acceleration, never correctness
  authority;
- routine maintenance performs bounded actions and does not rescan the whole
  corpus;
- only `CREATE INDEX`, explicit `REINDEX`, or an explicit repair rebuild derives
  the complete live corpus.

An operation that cannot prove these invariants retries or fails closed. It
does not publish a partial root, scan the corpus in a query backend, or fall
back to an older storage layout.

## Mutation And Convergence

Committed changes append ordered version records to linked L0. Lexical state is
immediately query-visible. For SAE, source text may remain lexical-pending until
the shared runtime completes semantic encoding; this keeps foreground writes
free of model inference.

The maintenance selector performs at most one bounded action per attempt:

1. complete an eligible semantic batch;
2. seal a pending L0 interval;
3. compact a selected segment or term range;
4. build or refresh a durable impact fold;
5. reclaim retired objects after the COW reader fence permits reuse.

A worker captures a root and eligible L0 frontier before doing work. Later
commits remain linked to the authoritative root and are not consumed by that
attempt. Before publication the worker revalidates the root, frontier, and
semantic contract. A mismatch turns the result into retryable work rather than
losing or duplicating a mutation.

## Reliable COW Publication

Maintenance builds immutable descendants outside the current root. It validates
their recursive page closure and then publishes one small WAL-logged metapage
switch.

- A crash or cancellation before the switch leaves the previous root and its
  linked L0 authoritative.
- A crash after the switch exposes the complete descendant root.
- Existing readers retain their relation/snapshot-owned root; new readers see
  the latest checked root.
- Reusing retired pages requires a non-blocking `AccessExclusiveLock` fence,
  old-reader drainage, and exact root revalidation.
- When the fence is busy, maintenance defers reuse or allocates append-only
  pages. It never waits behind foreground readers while holding publication
  authority.

VACUUM records exact dead-TID retirements in the same ordered lifecycle. Page
reclamation is separate from logical retirement: a record may cease to be
search-visible before its old physical pages become reusable.

## Preload And HOT_FOLD

Preload is independent from durable maintenance. The preload scheduler uses
`ii42.preload_timer_interval_ms`; convergence uses
`ii42.maintenance_timer_interval_ms`. The supervisor may wake at the shorter
interval, but each class runs only when its own schedule is due.

`ii42_generation_cache_preload(index regclass)`:

1. opens the index and validates its current v3 root;
2. walks only manifest-reachable relation pages through PostgreSQL buffers;
3. records a small exact-root `UNIFIED_WARM` marker when shared preload is
   configured;
4. returns the exact number of pages warmed.

The operation does not decode a complete posting image, perform document
inference, scan source rows, publish durable state, or create an independent
mutation cache. `auto_preload > 0` is a best-effort priority for the same
operation. Equal priorities are scheduled by relation size and then OID.

Maintenance may publish one optional exact-root HOT_FOLD projection from a
durable impact fold. Clearing the marker, evicting HOT_FOLD, restarting, or
starting a standby can only change latency. Page-native fallback must return
identical rows, scores, and order.

## Payload Health And Admission

Before warming or maintaining an index, the product validates the current root
and its physical/reachable page bounds. Impossible bounds are reported as
corrupt with `rebuild_required=true` before a large allocation or traversal.

Automatic rebuild-like work is guarded by
`ii42.maintenance_rebuild_memory_budget`. Diagnostics expose the standard,
compact, spill, or semantic-stream estimate and selected builder. If no bounded
builder fits, automatic maintenance preserves the readable root and reports
`reason=memory_budget`.

Explicit `CREATE INDEX` and `REINDEX` are controlled whole-corpus operations.
They may use:

- a standard in-memory BM25 builder for small payloads;
- a compact builder with reduced intermediate state;
- a spill builder backed by PostgreSQL temporary files;
- a semantic-stream builder that keeps document batches and posting streams
  bounded while shared runtime workers perform inference.

Explicit operations may continue with a bounded spill/stream path after a
notice because the operator requested the rebuild. Routine convergence never
silently expands into a full-corpus operation.

## Restart And Replication

Only relation pages and root publication require WAL durability. Exact-root
markers, worker state, and HOT_FOLD residency are rebuilt after restart.

Physical standbys validate and query replayed roots through the same page-native
path. They may prewarm replayed relation pages and derived residency, but do not
perform primary-side durable maintenance while in recovery. Promotion resumes
normal worker ownership from the replayed root and linked L0.

## Diagnostics

Use the privileged diagnostics to inspect the current control plane:

- `ii42_index_details(regclass)` for physical root and durable debt;
- `ii42_generation_cache_state(regclass)` for text diagnostics;
- `ii42_generation_cache_state_json(regclass)` for structured v3 root,
  linked-L0, worker, arena, and derived-residency state;
- `ii42_index_try_maintain(regclass)` for one non-blocking bounded attempt;
- `ii42_index_maintain_due(integer)` for role-scoped due work.

Decoded generation descriptors, independent lexical/tombstone holders, and
generation-v2 page coordinates are not installed status or readiness fields.

## Validation Contract

Release qualification requires:

- warning-clean PostgreSQL 18 build and isolated SQL regression;
- exact rows, scores, and order against the independent page-native oracle;
- committed, aborted, savepoint, same-transaction, and old-snapshot CRUD;
- semantic completion, quarantine, bounded retry, and later-fold parity;
- crash/cancel before and after root publication;
- exact-root/HOT_FOLD clear, eviction, rewarm, and cold fallback;
- VACUUM dead-TID retirement, COW reader fencing, reuse, and storage plateau;
- concurrent readers, writers, maintenance, and DDL without lock inversion;
- physical replication, standby prewarm, restart, and promotion behavior;
- bounded backend-private memory and runtime-worker session ownership;
- BM25-only exactness and performance with SAE disabled;
- staged extension behavior from the exact package under qualification.

The current command matrix and evidence counts live in
[Testing And Validation](testing-and-validation.md) and
[Engineering Plan And Issue Ledger](convergent-segmented-index-implementation-plan.md).
