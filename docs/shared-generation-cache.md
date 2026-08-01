# Shared Runtime And Residency

This document describes the current convergent-v3 memory and warmup contract.
The filename is retained so existing documentation links remain stable. It does
not imply that a decoded generation cache is query authority.

For per-backend workspace limits and capacity planning, see
[Connection Memory and Index Prewarming](connection-memory.md).

## Product Invariant

The PostgreSQL index relation is the only durable search authority:

- the metapage selects one checked COW root;
- document/version, term, prefix, segment, fold, and linked-L0 state remain in
  relation pages and follow PostgreSQL WAL;
- ordinary queries use PostgreSQL shared buffers, fixed-size page cursors, a
  bounded matching-L0 projection, one accumulator, and one top-k;
- an exact-root marker or HOT_FOLD projection may improve latency but cannot
  change rows or scores;
- no ordinary query decodes or retains an index-sized v3 image in a backend.

SAE has one additional hard boundary: model sessions, tokenizers, request
queues, and runtime health are postmaster-owned. An application backend never
loads ONNX Runtime state or a model checkout.

## Deployment Modes

### BM25 Only

Current v3 BM25 relation pages use PostgreSQL shared buffers. Small BM25-only
indexes may also use a bounded backend compatibility cache when no shared tier
is configured. Legacy decoded BM25 payloads may use DSM while ARCH-3 keeps the
independent v2 differential oracle available. Neither path is a second durable
index or a v3 root authority.

### Semantic Enabled

SAE requires:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '8GB'
```

The positive arena currently reserves shared runtime and residency capacity.
SAE fails closed when preload/runtime service is unavailable; it never falls
back to a per-backend model session or index-sized private cache.

`ii42.shared_generation_cache_size` is a retained public name. For v3, size it
from measured runtime-worker/session footprint, queue capacity, exact-root
registry, and optional HOT_FOLD residency. Do not size it from the full posting
payload or a complete mutable-tail image: relation pages remain managed by
PostgreSQL shared buffers.

## Query Lookup

A convergent-v3 query:

1. opens the index relation and pins its PostgreSQL snapshot;
2. reads and validates one metapage/root identity;
3. opens fixed-size cursors over exact folds or immutable extents;
4. projects only matching snapshot-visible linked-L0 records;
5. accumulates scores and selects one exact top-k;
6. revalidates semantic runtime/contract identity where applicable.

Same-transaction read-your-writes follows the same checked-root and
snapshot-visible L0 path. Transaction cleanup releases its bounded scratch.
No complete transaction-local unified index view is retained.

The full decoded snapshot and full-overlay scorer remain diagnostics and
differential-test oracles only. They are not installed query fallbacks and must
not be used to justify backend memory, freshness, or latency claims.

## Preload And HOT_FOLD

`ii42_generation_cache_preload(index regclass)` warms the current root:

```sql
SELECT ii42_generation_cache_preload('docs_search_idx'::regclass);
```

For v3 it reads relation-owned pages through PostgreSQL buffers and records a
small exact-root marker. When a durable impact fold is eligible, a worker may
also publish one exact-root HOT_FOLD projection. The durable fold remains
authority. Cache clear, pressure eviction, restart, or standby startup may
remove the marker/projection; queries remain exact through page-native fallback.

Indexes opt into proactive warmup with `auto_preload`:

```sql
ALTER INDEX docs_search_idx SET (auto_preload = 10);
```

`auto_preload = 0` disables proactive warmup only. Positive values are
best-effort priorities. The preload worker skips roots that are already warm,
busy, invalid, or cannot fit optional derived residency. It never scans source
rows, performs document inference, or publishes durable index state.

## Root Changes And Reclamation

`CREATE INDEX`, explicit `REINDEX`, and bounded maintenance may publish a new
checked root. Existing scans retain their relation/snapshot-owned root; new
scans observe the latest root. Derived entries are keyed by relation locator,
root identity, storage version, and semantic contract when applicable, so an
old entry cannot attach to a new root.

Durable page reuse remains governed by the COW/old-reader fence and root
revalidation. Shared residency leases are scoped to an active scan, SRF, or
transaction rather than an idle backend lifetime. Releasing or evicting a
derived entry never reclaims relation pages and never advances the durable root.

## Restart And Replication

Only relation pages and metapage publication are WAL state. On restart, derived
markers and HOT_FOLD residency are rebuilt from the current relation root. A
physical standby follows the same preload-only path after WAL replay and never
performs primary-side durable maintenance while in recovery.

Every node serving SAE queries must install the same II-42 binary, ONNX Runtime,
server configuration, and digest-valid model checkout. Runtime or contract
mismatch fails readiness/query closed; it never changes scorer or falls back to
BM25.

## Diagnostics

Current privileged diagnostics include:

- `ii42_generation_cache_state(index regclass)`;
- `ii42_generation_cache_state_json(index regclass)`;
- `ii42_generation_cache_preload(index regclass)`;
- `ii42_generation_cache_clear()`.

For v3, readiness and maintenance decisions come from the checked root,
physical/reachable page closure, linked active/pending L0, COW semantic debt,
runtime health, and optional exact-root/HOT_FOLD state. Remaining fields named
`*_delta_cache_*` or `shared_holder_effective` are legacy-v2 differential
telemetry until ARCH-3 isolates them. They are not v3 readiness authority and
may remain zero for a healthy index. Structured status no longer exposes
decoded-cache pressure.

`ii42_generation_cache_clear()` clears volatile compatibility caches,
descriptors, exact-root markers, and HOT_FOLD projections. It does not modify
the relation, root, linked L0, semantic debt, or query results.

## Capacity And RSS

Use proportional/shared-memory evidence rather than summing process RSS:

- PostgreSQL shared buffers and the OS page cache hold relation pages;
- the configured arena holds runtime/registry/optional-residency state;
- each runtime worker owns a bounded model-session LRU;
- each backend retains only bounded query workspace;
- SAE backends own no model session and no index-sized posting image.

Increasing-corpus and multi-backend tests must show backend-private retained
memory stays bounded. A warm marker by itself is not sufficient evidence; the
gate must measure backend private dirty/anonymous memory and runtime-worker RSS.

## Qualification

Release qualification covers:

- exact rows, scores, and ordering against the independent golden oracle;
- active/pending linked-L0, same-transaction, old-snapshot, and VACUUM states;
- cache clear, eviction, restart, and physical-standby cold recovery;
- increasing-corpus and connection-churn RSS;
- cold/warm p50, p95, p99, and QPS with and without optional HOT_FOLD;
- zero corpus scans and zero index-sized backend state on ordinary v3 queries;
- BM25-only correctness and performance with SAE disabled.

Legacy v2 decoded-cache benchmarks remain useful only to qualify the independent
oracle until ARCH-3 isolation. They are not product acceptance gates for the
page-native v3 query path.
