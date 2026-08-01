# Index Parameters

`ii42` exposes index parameters as PostgreSQL reloptions:

```sql
CREATE INDEX docs_body_bm25_idx
    ON docs USING ii42 (body)
    WITH (
        method = 'lucene',
        idf_method = 'lucene',
        k1 = 1.5,
        b = 0.75
    );
```

This page is the compact reference for those `WITH (...)` options. Use it
together with [Supported Input Types](input-types.md) and
[Index Policy](index-policy.md).

## Policy Guide

This page lists every index reloption. For scenario-based presets, the behavior
of `consistency = 'realtime'`, `'eventual'`, and `'manual'`, and scheduler
guidance, see [Index Policy](index-policy.md).

## Index Type Contract

`sae` is the single product capability switch:

| Parameter | Default | Meaning |
| --- | --- | --- |
| `sae` | `false` | `false` creates an exact BM25S index. `true` creates a BM25S+SAE unified-posting index and resolves the default model contract. |

SAE options require explicit `sae=true`; no implicit mode inference is
performed.
When `model_path` is omitted, the server uses `ii42.sae_model_path` (whose
startup default may come from `II42_SAE_MODEL_PATH`). The checkout manifest
supplies model id, atom space, runtime, and scoring profile. Index-level values
override manifest values only when an advanced deployment needs them.

| SAE parameter | Meaning |
| --- | --- |
| `model_path` | Optional digest-validated checkout override. |
| `model` | Optional manifest model-id override. |
| `atom_space` | Optional manifest atom namespace override. |
| `scoring_profile` | Optional manifest scorer override. |

Corpus encoding is not an index parameter. `CREATE INDEX` and every rebuild
encode the source rows and publish the identity map plus one merged posting
payload as one physical generation. No external corpus relation can be
attached. A checkout may declare `runtime_parameters.max_batch_size`; this
controls internal build/rebuild inference, realtime mutation inference, and
eventual background semantic completion. It does not batch
`ii42_search(...)` requests and is not a per-index reloption. Mutation queues
also flush at 256 rows or 8 MiB, whichever limit is reached first. Eventual
foreground flushes do not invoke the document model.

The best build batch is hardware- and sequence-length-dependent. Checkout
publishers should benchmark the intended deployment and set
`runtime_parameters.max_batch_size` explicitly. The P2 checkout publisher
accepts `--max-batch-size`; the supported range is 1 through 32. This setting
does not change the latency-sensitive single-query path.

Same-transaction read-your-writes and older MVCC snapshots can require an
exact transaction-local compiled delta view because such private visibility
cannot be published to other backends. This is not an index reloption or a
second index lifecycle. The session budgets
`ii42.sae_local_delta_cache_max_records` and
`ii42.sae_local_delta_cache_max_bytes` bound the exception; unchanged
identity/snapshot pairs are reused within the transaction and local DML
invalidates them.

A larger batch is not automatically the best online-build profile. Each
runtime worker processes one healthy batch to completion; query arrival does
not preempt it. Cancellation and the liveness guard may terminate a failed
request, but are not a scheduling policy. A large build batch can therefore
increase query latency while an index is being built. The worker pool reserves
one healthy execution lane and one response slot from document work, but that
is not a substitute for a bounded batch window. Use the largest batch only for
an offline bulk build. For an online concurrent build, select a batch that
bounds the measured inference window on the target CPU or accelerator, and
verify single-query latency while the build is active.

## Partitioned tables

An ii42 generation requires one corpus-wide document ordinal space, one set of
BM25 corpus statistics, and one physical TID namespace. PostgreSQL partitioned
parent indexes have no physical storage and create one independent ii42
generation per child. Consequently, a partitioned parent cannot provide one
correctly calibrated global top-k through `ii42_search(...)`.

`ii42_index_status(...)` therefore reports
`partitioned_parent_not_supported`, and search fails closed with an actionable
error. Child indexes remain independently queryable. For one globally ranked
product index, materialize an unpartitioned search table; do not merge child
scores as though they shared corpus statistics.

Every physical generation carries one contract signature. For exact BM25 it
binds the indexed column shape, scorer parameters, field mode, and effective
scalar tokenizer configuration. For SAE it binds the indexed column shape and
the digest-validated model checkout. Changing the effective checkout, including
the server default, makes existing SAE generations fail closed with
`runtime_generation_mismatch`; run `REINDEX` before serving traffic. Restoring
the exact checkout restores readiness without changing index bytes. Model
checkout paths must be immutable in production because artifact digests and
the canonical manifest are bound into every built generation.

`ii42_index_status(...)` performs the explicit deep artifact audit for an SAE
index. A missing or digest-mismatched artifact reports
`model_artifacts_valid = false`, sets `blocker = 'model_artifact_invalid'`, and
keeps `query_ready = false`. Normal backend startup and checkout-signature
calculation use the canonical manifest and its declared artifact digests, so
they do not rehash every large model file merely to open a new connection.

Changing index type is also a stored-layout change. Enable SAE, then rebuild:

```sql
-- Reset any explicitly stored BM25-only options first. This example index
-- had custom scoring and tokenizer settings.
ALTER INDEX docs_search_idx RESET (k1, text_lowercase);
ALTER INDEX docs_search_idx SET (
    sae = true,
    model_path = '/srv/ii42/models/current'
);
REINDEX INDEX docs_search_idx;
```

Reset every explicitly stored BM25-only scoring, tokenizer, field, delta, and
overlay option before enabling SAE. Defaults do not need to be reset. PostgreSQL
keeps explicit reloptions across `ALTER INDEX`, and SAE rejects options that
would imply a second lexical scoring or maintenance contract.

To return to exact BM25, first remove model-only overrides, disable SAE, and
rebuild:

```sql
ALTER INDEX docs_search_idx RESET (
    model,
    model_path,
    atom_space,
    scoring_profile
);
ALTER INDEX docs_search_idx SET (sae = false);
REINDEX INDEX docs_search_idx;
```

Until the rebuild completes, `ii42_index_status(...)` reports a physical-layout
mismatch and `ii42_search(...)` fails closed. PostgreSQL never interprets an
old generation using the newly requested scorer.

Callers do not inspect these options to choose code paths. `ii42_search`,
`ii42_index_status`, the `ii42_index_*maintain` family, and
`ii42_index_drop` dispatch from the stored contract.

## Scoring Parameters

These parameters apply only to `sae=false` and affect the stored BM25 payload.
They are rejected for `sae=true`, whose normalization and scoring contract comes
from the digest-validated model manifest. Set them before building the index. If
one changes later with `ALTER INDEX ... SET (...)`, status reports
`runtime_generation_mismatch` and search fails closed until `REINDEX` publishes
one matching generation. Restoring the exact effective options restores the
old generation without rewriting pages.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `method` | `'lucene'` | BM25 scoring variant used for term weighting. Supported values are `'robertson'`, `'lucene'`, `'atire'`, `'bm25l'`, and `'bm25+'`. |
| `idf_method` | `'lucene'` | IDF variant. It accepts the same values as `method`. |
| `k1` | `1.5` | BM25 term-frequency saturation parameter. It must be nonnegative, finite, and representable as PostgreSQL `real`. |
| `b` | `0.75` | BM25 document-length normalization parameter in the standard `[0, 1]` domain. |
| `delta` | `0.5` | Delta parameter used by the BM25L and BM25+ variants. It must be nonnegative, finite, and representable as PostgreSQL `real`. |
| `create_empty_token` | `true` | Adds an empty token for integer-token indexes so empty documents can still be represented consistently. |

## Text Processing Parameters

These parameters apply only to `sae=false` scalar `text` and `varchar` indexes,
where the extension tokenizes raw text at the index boundary. They are rejected
for `sae=true`; model input normalization belongs to the checkout. Pretokenized `text[]`,
`varchar[]`, and `int4[]` inputs are already token streams and do not need this
index-time scalar tokenizer path.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `text_lowercase` | `true` | Applies Unicode-aware case folding before indexing scalar text. |
| `text_stopwords` | `NULL` | Comma-separated stopword list for scalar text tokenization. `NULL` means no index-level stopword filter. |
| `text_stem_english` | `false` | Applies English Porter stemming to scalar text tokens. |
| `text_fold_diacritics` | `false` | Folds Latin diacritics before indexing scalar text. |

The product query is `ii42_search(index_name, ...)`. Exact-BM25 support helpers
such as `ii42_prepared_query(index_name, ...)`, `ii42_query(index_name, ...)`,
and
`ii42_query_prepared(...)` inherit omitted scalar text options
from the named index. Raw SQL expressions outside a real index scan do not
silently discover hidden index reloptions; use the index-bound helpers when
text-processing alignment matters.

Changing an effective scalar text-processing option follows the same contract
rule as changing a scorer parameter: no old posting payload is interpreted with
the new tokenizer. Eventual maintenance also refuses a lightweight delta fold
across a contract boundary and performs a heap-backed rebuild instead.

## Multicolumn Parameters

These parameters apply only to `sae=false` multicolumn `text[]`, `varchar[]`,
`text`, and `varchar` indexes. `field_aware` is rejected for `sae=true`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `field_aware` | `false` | When `false`, a multicolumn index is a fused-document index. When `true`, each indexed column gets a field-scoped internal token namespace. Generic direct APIs search all fields with equal weight for token and simple raw term queries; `ii42_field_aware_query_tokens(...)` and `ii42_field_aware_query(...)` can apply query-time field weights inside one multicolumn index. This is field-aware retrieval, not BM25F and not per-field length normalization. |

See [Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md) and
[Field-Aware Indexes](field-aware-indexes.md).

## Maintenance Parameters

These parameters control how mutable indexes react to `INSERT`, `UPDATE`,
`DELETE`, and `VACUUM`. They are validated against the selected `consistency`
policy. Parameters that do not apply to that policy must be removed instead of
being set to their default values.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `consistency` | `'realtime'` | Selects the maintenance consistency model. BM25 realtime appends exact delta/debt and folds it during post-transaction maintenance. SAE realtime compiles complete unified records synchronously. SAE eventual appends exact lexical-pending records without foreground model inference, then completes semantic postings in bounded background batches before compaction. `'manual'` marks writes stale and requires explicit maintenance without a query overlay. |
| `auto_rebuild_threshold` | `0` for BM25 realtime, `50000` for eventual and automatic SAE | Valid for `sae=false` realtime/eventual and `sae=true` realtime/eventual. It triggers consolidation from pending write/delete counts. |
| `auto_rebuild_delta_bytes` | `0` for BM25; self-sized for automatic SAE | Valid for `sae=false` realtime/eventual and `sae=true` realtime/eventual. For automatic SAE indexes, an unset value self-sizes to the smaller of 256 MB and one sixteenth of the shared arena, with a 64 KB floor. The conservative arena fraction accounts for the observed 7x-12x expansion from durable delta bytes to compiled shared-cache bytes. An explicit value overrides the derived threshold; admission failure defers compaction without dropping the exact delta. |
| `auto_rebuild_churn_ratio` | `0.0` | Valid only for `sae=false` realtime. It must be finite and nonnegative. Pending changes divided by indexed document count. |

For `sae=false` realtime, exact committed query results use snapshot-filtered
fold, immutable-extent, and linked-L0 reads; post-transaction maintenance
seals or folds committed debt.
Unrepresentable same-transaction state fails closed instead of publishing a
replacement from a transaction callback.
For `sae=true` realtime, complete relation-owned delta records are exact after
commit. For `sae=true` eventual, the relation-owned delta is exact for its
declared progressive state: committed lexical postings are immediately visible,
while the semantic portion remains explicitly pending until a matching
background completion is durable. Count/byte thresholds control bounded
background compaction. Neither policy accepts `auto_rebuild_churn_ratio`.

## Eventual Consistency Parameters

These parameters apply only to `sae=false` foreground reads when
`consistency = 'eventual'`. Semantic-enabled indexes reject them because their
unified delta, including any lexical-pending records and later semantic
completions, is part of the mandatory query surface rather than an optional
overlay budget. They do not decide when the background worker completes
semantic work or compacts the full index; use the applicable rebuild threshold
for compaction.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `query_overlay_max_records` | `50000` | Maximum pending delta records that a query may merge inline under the eventual policy. `0` disables inline overlay. |
| `query_overlay_max_bytes` | `16777216` | Maximum pending delta bytes that a query may merge inline under the eventual policy. `0` disables inline overlay. |

BM25 query-time overlay is only used when the current manifest uses convergent
relation storage and records an exact linked-L0 frontier. Readers never infer
the frontier from relation EOF. Older on-disk storage
layouts are not query-compatible with the current product contract; health
checks mark them
`unsupported_storage_layout` / `rebuild_required`, and the index must be
rebuilt from the heap into the current convergent layout.

For semantic-enabled eventual mode, each changed row appends one exact lexical
posting map plus a semantic-pending mutation identity. The writer does not call
the model. Queries score inherited folds, immutable extents, visible
lexical-pending records, matching semantic completions, and retirements as one
logical unified surface.
The maintenance worker first encodes a bounded pending batch and publishes each
completion against the exact tuple/version mutation; only then may a later
maintenance phase seal or compact the eligible completed prefix into a
descendant manifest.
A newer update, delete, `REINDEX`, or model-contract change retires an obsolete
completion. Candidate traversal also checks current heap visibility, so a
committed delete cannot consume a top-k slot before VACUUM materializes its
tombstone.

Foreground admission remains bounded if completion cannot make progress. The
record limit is the larger of 4,096 and four times the effective
`auto_rebuild_threshold`; the byte limit is the larger of 64 MiB and four
times the effective `auto_rebuild_delta_bytes`. Reaching either physical-delta
limit rejects the next mutation batch with SQLSTATE `54000` until maintenance
restores headroom. Serialized append-time admission is authoritative under the
per-index append fence. One globally accepted batch may cross a target by at
most 256 records or 8 MiB; every following batch is rejected until maintenance
restores headroom. Physical append-only debt is counted deliberately, including
completions, tombstones, and records that heap MVCC later proves inapplicable,
so an unhealthy worker cannot turn fast writes into unbounded relation growth.

The query path derives one exact unified delta cache from those records. For
`sae=true` the ordinary cross-backend cache must be shared; there is no
backend-local or DSM product fallback. The transaction that modified the index
may build one exact local read-your-writes view because a shared publisher
cannot observe its uncommitted heap version; that view is never published and
dies with the transaction. The cache is not a reloption, relation, WAL object,
or second maintenance policy. Its identity includes the active relation
locator, generation, cache epoch, delta extent and counters, and semantic
runtime contract signature. Readers acquire the relation and shared mutation
snapshot before reading that identity and retain the snapshot through cache
acquisition. A query waits up to `ii42.sae_delta_cache_wait_timeout` for a
bounded targeted worker to publish a missing shared identity and fails closed
at the timeout; it never accepts an older prefix or falls back to a base full
scan.

## Shared-Preload Parameters

`auto_preload` affects optional proactive residency. The shared arena itself
is mandatory for `sae=true` and optional for BM25-only indexes. Neither changes
scoring or consistency semantics.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `auto_preload` | `0` | Best-effort automatic shared-preload priority. `0` disables background preload only. Positive values mark the index for background preload when `shared_preload_libraries` includes `ii42` and `ii42.shared_generation_cache_size` is positive. Larger values are attempted first; equal values have no ordering guarantee for background warmup. Foreground pressure eviction prefers ordinary `auto_preload = 0` residents first, then lower-priority preloaded residents, and only then same-priority/higher-priority residents as a last-resort query tradeoff. When the shared-preload arena is configured, frontend queries first try shared-preload publication; DSM-eligible large generations remain share-required, while small non-DSM generations may fall back to backend-local decoding only after shared attach, wait, publish, and eligible pressure eviction cannot admit them. |

The following shared-runtime, mutation-admission, and background-maintenance
controls are GUCs, not per-index reloptions:

| GUC | Default | Meaning |
| --- | --- | --- |
| `ii42.maintenance_worker_limit` | `1` | SIGHUP-reloadable extension-level background maintenance worker cap, clamped to PostgreSQL `max_worker_processes`. Each worker maintains at most one due index. |
| `ii42.preload_timer_interval_ms` | `1000` | Shared-preload warmup interval. This is independent from maintenance throttling so startup drains all currently due marked `auto_preload` indexes before rebuild catch-up. Values below `1000` are clamped to one second. |
| `ii42.maintenance_timer_interval_ms` | `60000` | Background rebuild/catch-up interval. Without `shared_preload_libraries`, frontend touch wakeups use the same value as their cooldown. Values below `1000` are clamped to one second. |
| `ii42.maintenance_rebuild_memory_budget` | `32768MB` | Automatic rebuild admission guard. BM25-only indexes choose standard, compact, then spill. Model-backed indexes use `semantic_stream`, estimated from retained document maps, `work_mem`, and bounded encoder state rather than full posting bytes. If the selected bounded path does not fit, maintenance skips with `reason=memory_budget` instead of forcing swap. `0` disables the guard. |
| `ii42.sae_delta_cache_wait_timeout` | `30000ms` | Maximum time a semantic query waits for the exact shared mutable-delta cache. The query wakes a targeted bounded publisher and fails closed at the timeout instead of accepting an older identity, building a private cache, or scanning the corpus. |
| `ii42.sae_delta_cache_headroom_percent` | `25` | Percentage of the shared arena reserved before aggregate active unified-delta bytes plus the current missing-tail estimate trigger incremental compaction. Values range from 10 through 45. |
| `ii42.sae_transaction_mutation_max_bytes` | `64MB` | Per-transaction retained-byte budget across pending SAE mutation batches and indexes. Before a new row would cross the budget, the largest active batch is serialized to the durable delta. A single mutation larger than the budget fails with SQLSTATE `54000`. The minimum is 16 MiB. |
| `ii42.control_database` | `postgres` | Stable database used by the shared runtime pool and cluster maintenance supervisor. This is restart-only. Use a dedicated non-template database if `postgres` may be renamed or removed. |
| `ii42.runtime_liveness_timeout` | `5min` | Maximum wall-clock duration of one ONNX Runtime execution. Cancellation or expiry cooperatively terminates the run; a provider that ignores termination is isolated by worker-process restart after a five-second grace. `0` disables the guard. This is restart-only and does not impose a normal SQL request deadline. |

The shared-preload resident registry is sized automatically from
`ii42.shared_generation_cache_size`; it is not a separate preload count
limit. The arena size remains the real admission control for large indexes.
On Linux, the extension also gives the shared-preload arena a best-effort
`MADV_HUGEPAGE` hint. Set
`/sys/kernel/mm/transparent_hugepage/shmem_enabled=advise` if the deployment
should let resident generations use shared transparent huge pages and reduce
fresh-backend page-table fault cost.

The maintenance, preload timer, and rebuild-budget settings are global
`SIGHUP` GUCs and take effect after a configuration reload.
`ii42.sae_model_path` is also a `SIGHUP` deployment default; reloading it does
not rewrite or reinterpret an existing index generation.
`ii42.shared_generation_cache_size`, `ii42.runtime_worker_count`,
`ii42.runtime_liveness_timeout`, `ii42.control_database`,
`ii42.onnxruntime_session_cache_size`, and
`ii42.onnxruntime_intra_op_threads` are postmaster settings because they size
shared memory or initialize runtime worker resources; changing any of them
requires a PostgreSQL restart. `runtime_worker_count` controls true concurrent
inference and also multiplies the number of independently retained model
sessions. Three workers are the minimum for one build to execute two document
batches concurrently while retaining the query lane. A positive shared cache
size and
`shared_preload_libraries = 'ii42'` are required before creating or querying an
SAE index. None of these settings is a per-index knob.

Example configuration for the recommended shared-preload deployment:

```conf
shared_preload_libraries = 'ii42'
ii42.shared_generation_cache_size = '64GB'
ii42.control_database = 'ii42_control'
ii42.runtime_worker_count = 2
ii42.runtime_liveness_timeout = '5min'
ii42.maintenance_worker_limit = 1
ii42.preload_timer_interval_ms = 1000
ii42.maintenance_timer_interval_ms = 60000
ii42.maintenance_rebuild_memory_budget = '32768MB'
ii42.sae_delta_cache_headroom_percent = 25
```

Mark hot indexes for proactive startup residency with:

```sql
ALTER INDEX docs_bm25_idx SET (auto_preload = 1);
```

`auto_preload` affects preload priority only. It does not change freshness,
scoring, or the rebuild builder selection. It also influences foreground
cache-pressure victim selection: unreferenced residents with no
`auto_preload` mark are cheaper to evict than marked hot residents. A resident
with an active scan reference is never a valid eviction victim.

The memory budget is a safety gate, not a guarantee that large indexes will be
maintained automatically. The current automatic choices are:

| Builder | Automatic condition | Notes |
| --- | --- | --- |
| `incremental_unified` | The SAE base is healthy, complete, and compatible with the runtime contract, and the semantic workspace estimate fits. | Rebuilds from persisted base rows, unified delta, tombstones, and MVCC TID visibility without source-text scan or document inference. |
| `semantic_stream` | An SAE full rebuild or recovery is required and the retained document-map, `work_mem`, and bounded encoder workspace estimate fits. | Spills posting pairs and sort state to PostgreSQL temporary files and streams publication. |
| `standard` | `standard_estimated_bytes <= budget_bytes * 0.60` and active payload is below the standard payload cap. | Fast path for genuinely small indexes with large headroom. |
| `compact` | Standard was rejected, `compact_estimated_bytes <= budget_bytes * 0.75`, and active payload is below the compact payload cap. | Lower-memory in-memory path for smaller medium indexes. |
| `spill` | Compact was rejected and `spill_estimated_bytes <= budget_bytes`. | Safe large-index path; spills term entries to PostgreSQL temp files and streams publish. |
| skip | Spill estimate also exceeds `budget_bytes`. | Returns `reason=memory_budget` and leaves the readable resident generation in place. |

`incremental_unified` and `semantic_stream` are the SAE builder paths and use
the semantic workspace estimate. The standard, compact, and spill ladder is for
BM25. Its standard and compact payload caps are hard-coded safety rails. The
current code uses a `1GB` active-payload cap for standard and a `512MB` cap for
compact. Larger BM25 payloads go directly to spill when its estimate fits.

The estimate fields are conservative admission bounds:

| Estimate field | Formula | Applies to |
| --- | --- | --- |
| `spill_estimated_bytes` with `semantic_stream` or `incremental_unified` | `2 * (identity bytes + document-start bytes) + work_mem + 32MB` | SAE retained maps, external sort, and bounded batch/SPI state |
| `standard_estimated_bytes` | `active_payload_bytes * 6` | BM25 |
| `compact_estimated_bytes` | `active_payload_bytes * 4` | BM25 |
| `spill_estimated_bytes` | `active_payload_bytes * 2` | BM25 |

The extra `40%` standard-builder and `25%` compact-builder budget headroom is
intentional: rebuild RSS includes allocator fragmentation, PostgreSQL executor
state, shared-buffer effects, and resident shared-preload pressure that are
not perfectly captured by the coarse payload multipliers. The spill builder
writes compact `(term_id, doc_id, tf)` entries to PostgreSQL temporary files
and streams the final serialized payload directly into staged generation pages,
so the full `index_bytes` copy is not allocated during online maintenance or
explicit `CREATE INDEX` / `REINDEX` once a low-memory builder is selected.
With the default `32768MB` budget, PubMed/arXiv-sized indexes are expected to
use spill; if even the spill estimate exceeds the budget, automatic workers
skip safely.

Explicit `CREATE INDEX` / `REINDEX` uses the same estimates and headroom for
builder choice, but it does not skip permanently when no builder fits. It emits
a `NOTICE` and uses `semantic_stream` for SAE or `spill` for BM25 because the
operator explicitly requested a controlled rebuild.

Use the `standard_estimated_bytes`, `compact_estimated_bytes`, and
`spill_estimated_bytes` fields in a `ii42_index_try_maintain(...)` result
to size the setting. A budget below all estimates means automatic maintenance
will not rebuild that index; choose a larger value only if the host has enough
headroom after shared buffers, the shared generation arena, active query memory,
and the operating system cache.

The same fields are also visible through:

```sql
SELECT ii42_generation_cache_state('docs_bm25_idx'::regclass);
```

See [Index Policy](index-policy.md) for the operational behavior of these
parameters, their policy-specific validity rules, and minimal scheduler
guidance.
