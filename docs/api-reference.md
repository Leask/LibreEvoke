# API Reference

This page groups the SQL surface by role instead of listing every
function in implementation order.

For the full signature inventory, result types, operational helpers, and
catalog-visible support functions, see [Functions](functions.md).

## Product Retrieval

Convenience retrieval over text-backed indexes:

- `text[]`
- `varchar[]`
- `text`
- `varchar`

- `ii42_search(...)` is the application API. It dispatches from the index
  `sae` contract to exact BM25 or semantic-enabled unified-posting search.
- `ii42_query(...)` is the owner-only exact-BM25 diagnostic implementation.
  It is not granted to `PUBLIC` and cannot become an alternate application
  route.

The product API matrix is deliberately identical for both index types:

| Operation | API |
| --- | --- |
| Create | `CREATE INDEX ... USING ii42 ... WITH (sae = false/true, ...)` |
| Search | `ii42_search(...)` |
| Inspect | `ii42_index_options(...)`, `ii42_index_status(...)` |
| Maintain (index owner) | `ii42_index_refresh/maintain/try_maintain` |
| Schedule (maintenance role) | `ii42_index_maintain_due(...)` |
| Drop (index owner) | `ii42_index_drop(...)` |

Retrieval, status/options inspection, and read-only index/cache diagnostics
all require `SELECT` on the indexed source relation. Internal implementation
helpers preserve this same ACL boundary and are not a separate application
surface.

Per-index mutation and maintenance also require ownership of the target index.
Global scheduler controls are revoked from `PUBLIC`; grant them only to a role
that owns, or is a member of the roles that own, the indexes it maintains.

II-42 currently fails closed when PostgreSQL row-level security is enabled on
the source relation. Applying an RLS filter after retrieving top-k candidates
would produce an incomplete and potentially information-leaking ranking; a
correct implementation must evaluate the policy during candidate traversal.
Use a non-RLS search table or a security-filtered materialized search relation.

`sae=false` is the default. `sae=true` uses `ii42.sae_model_path` unless the
index supplies `model_path`. Model identity, atom space, runtime, and scorer
defaults are resolved from the checkout manifest. Generation data is
corpus-specific and remains owned by the index lifecycle. SAE options without
an explicit `sae=true` are rejected rather than inferred.
The index build stores its own ordinal-to-TID map, so no external identity
configuration is required.

## Exact BM25 Support And Diagnostics

The following owner-only support APIs expose exact BM25 behavior for regression
tests and benchmarks:

- `ii42_query_ids(regclass, int4[], k, weight_mask)`
- `ii42_query_tokens(regclass, text[], k, weight_mask)`

They are not granted to `PUBLIC`. They reject `sae=true` indexes rather than
reading a duplicate lexical payload.

For supported source-column types and their trade-offs, see
[Supported Input Types](input-types.md). For exact multicolumn BM25
diagnostics, see [Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

For ordinary indexes, the optional tail arguments expose explicit query-time
normalization:

- `lowercase`
- `stopwords`
- `stem_english`
- `fold_diacritics`

Semantic-enabled indexes reject those BM25-only overrides. Their normalization
and weighting are fixed by the model manifest and scoring profile.

Prepared/index-bound query values:

- `ii42_prepared_query(...)`
- `ii42_ranked_query(...)`
- `ii42_fusion_weighted_query(...)`
- `ii42_fusion_field_query(...)`
- `ii42_fusion_weighted_queries(index_names[], query_text, weights, ...)`
- `ii42_fusion_field_queries(field_names[], index_names[], query_text, weights, ...)`
- `ii42_query_prepared(...)`
- `ii42_filter_query(ranked_query)`
- `ii42_fusion_query_weighted(weighted_queries[], k, candidate_k, weight_mask)`
- `ii42_fusion_query_fields(field_queries[], k, candidate_k, weight_mask)`
- `ii42_fusion_query(index_names[], query_text, weights, k, candidate_k, weight_mask, ...)`
- `ii42_fusion_query(field_names[], index_names[], query_text, weights, k, candidate_k, weight_mask, ...)`
- `ii42_field_aware_query_tokens(index_name, query_tokens, field_names, weights, k)`
- `ii42_field_aware_query(index_name, query_text, field_names, weights, k)`
- `ii42_order_tokens(prepared_query)`
- `ii42_order_tokens(ranked_query)`
- `ii42_order_tokens(index_name, query_text, ...)`

These owner-only helpers let diagnostics bind a parsed query configuration to
an explicit index context without changing the canonical execution path.

For scalar `text` and `varchar` indexes, omitted query options in
index-bound raw-query helpers inherit the named index's text reloptions.
That includes `ii42_prepared_query(index_name, ...)`,
`ii42_search(...)`,
`ii42_query(...)`, and
`ii42_query_prepared(...)`. This
makes prepared-query predicates and helper functions stable even when the
surrounding SQL does not use a real index scan.

For hot shared-holder eventual indexes, raw phrase/boolean retrieval also
participates in the same foreground delta contract as token retrieval. When
current shared lexical dynamic-tail cache or tombstone entries are resident, raw
queries attach them and merge/filter results before returning top-k hits. If
uncovered BM25 debt is not yet published into the shared holder, the foreground
query wakes maintenance. A mutation-proportional local lexical mini-index may
accelerate the current statement; all debt remains available through bounded
page-native L0 traversal instead of an operator-controlled visibility budget or
an unbounded backend cache.

When a query supplies `weight_mask`, the mask is defined over the pinned read
root's document-slot domain. Later L0 slots do not have safe mask entries yet,
so masked queries omit those slots. They still apply current retirement state
and wake maintenance, allowing background convergence to publish a descendant
root whose expanded slot domain callers can mask explicitly.

`ii42_ranked_query(...)` packages:

- a prepared/index-bound query
- the matching `<=>` order tokens
- the intended top-k
- an optional `weight_mask`

This is a convenience bundle for common filtered/ranked SQL shapes. It
does not change ranking semantics and it does not introduce a second
retrieval implementation.

For a full advanced example of weighted title/abstract/body search, see
[Multi-Field Search](multi-field-search.md).

For one-index fused `text[]` retrieval across multiple indexed columns,
see [Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

For one-index field-aware retrieval over a multicolumn index
created with `field_aware = true`, `ii42_search(...)` searches all fields
with equal weight. Extension-owner diagnostics may use
`ii42_field_aware_query_tokens(...)` or
`ii42_field_aware_query(...)` when a query needs custom
field weights or a field subset. The field-aware engine stores
field-scoped terms in one BM25 payload, but it does not implement BM25F
or per-field length normalization. See
[Field-Aware Indexes](field-aware-indexes.md).

For owner-only BM25/vector late-fusion diagnostics, see
[Hybrid Vector/BM25 Search](hybrid-search.md) and
[Hybrid Fusion Engine](hybrid-fusion-engine.md).

For type-specific usage guidance, see
[Supported Input Types](input-types.md).

The application score-carrying SQL surface is:

- `ii42_search(...)`

Owner-only exact and composition diagnostics also return the same row type:

- `ii42_query(...)`
- `ii42_query_prepared(...)`
- `ii42_fusion(left_hits, left_weight, right_hits, right_weight, k)`

These return `ii42_result_hit`, which carries the following fields:

- `ctid`
- `doc_id`
- `score`

Applications join the `ctid` returned by `ii42_search(...)` back to source
rows when they need row data and the query-time score.

This identity contract intentionally excludes partitioned parent indexes.
Each child has an independent TID space and corpus calibration, while the
parent owns no physical index generation. Parent status returns
`partitioned_parent_not_supported` instead of presenting a misleading global
top-k; child indexes remain individually usable.

This is preferred over a hypothetical scalar `score(id)` API because:

- retrieval and scoring stay on the same exact top-k path
- scores remain attached to the current query execution
- SQL avoids row-by-row re-scoring outside the retrieval executor
- planner behavior stays easier to reason about

For owner-run multi-field or multi-index score-fusion diagnostics, use:

- `ii42_fusion(...)`
- `ii42_fusion_weighted_query(...)`
- `ii42_fusion_field_query(...)`
- `ii42_fusion_query_weighted(...)`
- `ii42_fusion_query_fields(...)`

These helpers return `SETOF ii42_result_hit`. Fusion is post-retrieval
composition of query-scoped hit rows. The helpers are not granted to `PUBLIC`
and are not a replacement for `ii42_search(...)`.

`ii42_fusion_query_weighted(...)` is the more structured helper
for a small set of field- or index-specific prepared queries with
weights. It runs exact retrieval per query, then fuses the top-k result
sets by weighted score sum.

`ii42_fusion_field_query(...)` and
`ii42_fusion_query_fields(...)` make the field-labeled fusion contract
more explicit:

- each field has a stable field name
- each field still owns one weighted prepared query
- retrieval stays per field/index
- fusion still happens only after those top-k results exist

`ii42_fusion_weighted_queries(...)`, `ii42_fusion_field_queries(...)`,
and `ii42_fusion_query(...)` are the convenience layer for the
common case where multiple field indexes share the same query text and
normalization options.

For end-to-end examples, see
[Multi-Field Search](multi-field-search.md) and
[Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

For the opt-in single-index field-aware engine, see
[Field-Aware Indexes](field-aware-indexes.md).

## Owner-Only Hybrid Vector/BM25 Fusion

Hybrid fusion accepts generic candidate rows and therefore does not require
`pgvector`, VectorChord, or any vector type at extension install time.
The whole family is retained for owner-run regression and benchmark
diagnostics. It is not granted to `PUBLIC` and is not an application search
surface.

Types:

- `ii42_result_hybrid_candidate`
- `ii42_result_hybrid_hit`

Candidate constructors:

- `ii42_hybrid_candidate(source_name, ctid, raw_value, source_rank, weight, normalizer, direction)`
- `ii42_hybrid_bm25_candidate(source_name, ctid, score, source_rank, weight, normalizer)`
- `ii42_hybrid_vector_candidate(source_name, ctid, distance, source_rank, weight, normalizer)`
- `ii42_hybrid_bm25_candidates(source_name, index_name, query_text, weight, candidate_k, normalizer, ...)`

Fusion:

- `ii42_hybrid_fuse_candidates(candidates, k, fusion, rrf_k, epsilon)`

The owner-only fusion function is C-backed and remains a supported diagnostic
surface.

See [Hybrid Fusion Engine](hybrid-fusion-engine.md) for the execution model,
performance boundary, and validation coverage.

Supported fusion methods:

- `rrf`
- `score`

Supported score normalizers:

- `identity`
- `negative_distance`
- `inverse_distance`
- `minmax`
- `zscore`
- `rank`

For diagnostic comparisons, use `rrf` as the default for mixed BM25/vector
retrieval. Use `score` only after benchmarking a normalization strategy.

## Operators

Document predicate:

- `tokens @@ 'query text'`

Ordered retrieval surface:

- `ORDER BY tokens <=> ... ASC LIMIT k`
- `ORDER BY token_ids <=> ... ASC LIMIT k`

Owner-only prepared-query operator diagnostics:

- `tokens @@@ ii42_prepared_query(...)`
- `tokens @@@ ii42_filter_query(ii42_ranked_query(...))`
- `column @@@ ii42_prepared_query(...)`
- `ORDER BY tokens <=> ii42_order_tokens(ii42_prepared_query(...))`
- `ORDER BY tokens <=> ii42_order_tokens(ii42_ranked_query(...))`
- `ORDER BY tokens <=> ii42_order_tokens(index_name, query_text, ...)`

Important:

- `@@` is a boolean document-match predicate
- raw `@@` is exposed only for `text[]` and `varchar[]`; scalar `text` and
  `varchar` use `@@@ ii42_prepared_query(...)` because PostgreSQL already
  owns `text @@ text`
- `@@@` is the owner-only prepared-query boolean predicate
- if you want prepared-query filtering and SQL-native ranking together,
  use `@@@` plus `ii42_order_tokens(prepared_query)`
- `@@` is useful for filtering, not for ranking
- for scalar `text` and `varchar`, `@@@ ii42_prepared_query(...)`
  inherits omitted query options from the named index reloptions
- `<=>` is only true BM25 ordering when PostgreSQL chooses a real
  `ii42` index scan
- if you need the clearest exact BM25 contract regardless of planner
  shape, prefer `ii42_query_tokens(...)` or
  `ii42_query_ids(...)`

## Local Scalar / Token Helpers

The following public text utilities operate on one provided value at a time:

- `ii42_tokenize_text(text, ...)`
- `ii42_normalize_tokens(text[], ...)`
- `ii42_highlight(text[], text, ...)`
- `ii42_highlight(text, text, ...)`
- `ii42_highlight(varchar, text, ...)`
- `ii42_snippet(text[], text, ...)`
- `ii42_snippet(text, text, ...)`
- `ii42_snippet(varchar, text, ...)`

The following document-local exact matching and scoring helpers are owner-only
diagnostics:

- `ii42_match_prepared_query(text[], ii42_result_prepared_query)`
- `ii42_match_prepared_query(text, ii42_result_prepared_query)`
- `ii42_match_prepared_query(varchar, ii42_result_prepared_query)`
- `ii42_match_query(text, index_name, query_text, ...)`
- `ii42_match_query(varchar, index_name, query_text, ...)`
- `ii42_score_prepared_query(text[], ii42_result_prepared_query)`
- `ii42_score_prepared_query(text, ii42_result_prepared_query)`
- `ii42_score_prepared_query(varchar, ii42_result_prepared_query)`
- `ii42_score_query(text, index_name, query_text, ...)`
- `ii42_score_query(varchar, index_name, query_text, ...)`

Important:

- the local match and score helpers are document-local convenience helpers
- they are not granted to `PUBLIC`
- they use the existing local token match/score paths
- they do not access an index payload for top-k retrieval
- they are not the canonical exact BM25 retrieval contract
- wrappers that take `index_name, query_text, ...` are thin convenience
  layers over prepared-query helpers, not a separate scoring model
- when scalar text options are omitted, `index_name` overloads resolve them
  from the named index reloptions and then apply the local helper path

## Introspection and Maintenance

- `ii42_index_options(regclass)`
- `ii42_index_status(regclass)`
- `ii42_index_drop(regclass)`
- `ii42_index_details(regclass)`
- `ii42_index_policy_recommend(regclass, profile text)`
- `ii42_index_refresh(regclass)`
- `ii42_index_maintain(regclass)`
- `ii42_index_try_maintain(regclass)`
- `ii42_index_maintain_due(max_indexes integer DEFAULT 1)`
- `ii42_generation_cache_clear()`
- `ii42_generation_cache_state(regclass)`
- `ii42_generation_cache_state_json(regclass)`
- `ii42_generation_cache_preload(regclass)`

`ii42_index_options(...)` returns the effective `index_type`, `sae_enabled`,
and route source. `ii42_index_status(...)` adds common physical readiness and,
only when required by the stored contract, model deployment readiness.
`ii42_index_status(...)` also reports the single atomic generation manifest,
including its primary, optional posting, unified mutation delta, tombstone
state, and build contract signature. `query_ready` is false when the current
scorer, tokenizer, index type, or model checkout does not match the physical
generation.
On convergent segmented storage, `generation.docs_scope` is
`sealed_generation`; `generation.sealed_docs` is the immutable live count.
`generation.retirement_statistics` is `vacuum_convergent`: statement-snapshot
row visibility is immediate, but superseded and deleted tuple versions stop
contributing to corpus statistics after `VACUUM (INDEX_CLEANUP ON)` publishes
their retirement to the access method.
The linked mutation layer is reported independently through exact
`delta.records`, `delta.bytes`, `delta.upserts`, and `delta.retirements`, with
the same debt reflected by `details.pending_*` and `details.delta_*`.
For SAE eventual indexes,
`generation.delta.semantic_completion` reports whether completion is enabled,
pending records and bytes, oldest pending age, convergence, the fixed batch
limit, durable semantic-quarantine counts and bytes, whether both counts are
exact, oldest quarantine age, next retry delay, and bounded telemetry for
attempts, completed or retired records, retries, failures, throughput, and the
latest error.
Quarantined rows remain lexical-visible but are explicitly non-converged until
semantic completion succeeds or a later update, delete, or rebuild supersedes
their identity. Exact row identities and error metadata are available only to
the extension owner through
`ii42_index_semantic_quarantine_internal(regclass)`.

`ii42_index_status(...)` reports the durable linked-L0 frontier and semantic
completion debt directly. Physical active/pending linked-L0 capacity is the
write-safety authority; there is no separate decoded-cache or semantic-backlog
admission policy. Decoded-cache state, publication, pressure, and coverage
fields are absent from the v3 product contract.
For SAE indexes, status also performs a deep checkout artifact audit. It emits
`model_artifacts_valid = false` and `blocker = 'model_artifact_invalid'` when a
declared model artifact is missing or its SHA-256 digest differs; search then
fails closed. Ordinary connection startup does not hash all model artifacts,
so this explicit status path remains the authoritative deployment audit.
The index-bound status wrapper uses extension-owner privileges for that deep
server-local audit only after enforcing the caller's source-table ACL and RLS
gates. The arbitrary-path validator remains unavailable to application roles.
`ii42_index_drop(...)` is the common teardown operation; no sidecar cleanup is
required for SAE indexes. Its `payloads_dropped` result includes the primary
payload, relation-owned mutable and retirement sections, and the unified
posting section when `sae=true`. These compatibility labels describe logical
sections in the one index relation, not separately managed objects.

`ii42_index_maintain(...)` is intended for scheduled convergence of pending or
stale indexes. It no-ops when no maintenance is needed. For SAE eventual
indexes, one call may commit a bounded semantic-completion phase. A later call
may publish or compact the now-complete eligible prefix; callers must inspect
the result or status rather than assume one call always advances the generation.

`ii42_index_try_maintain(...)` is the non-blocking scheduler primitive.
For convergent indexes, it prepares one bounded seal, compaction, fold, or
reclamation transition and takes only a short non-blocking publication fence.
If the root changed or the fence is busy, it returns a retryable no-op rather
than mixing roots. For `sae=true`, lexical-pending records, matching semantic
completions, and retirements use the same linked-L0 and descendant-manifest
lifecycle. Semantic completion is prioritized before structural convergence
work.

`ii42_index_maintain_due(...)` scans automatic-policy (`realtime` and
`eventual`) indexes owned by the current role, then calls the same
try-maintenance primitive. It is revoked from `PUBLIC` and suitable for a
trusted pg_cron or systemd maintenance role, not an application query role.
That role must also satisfy each target index's ownership check. The public
entrypoint and built-in worker share one C candidate classifier and comparator:
query-visibility work precedes semantic completion, which precedes structural
convergence and optional workload folds. Urgent/stale state and the
database-local fairness cursor are applied by that same comparator. Manual
indexes are never discovered implicitly.
`auto_preload` controls proactive warmup; it does not suppress convergence for
a manually warmed or query-warmed index.
On a standby or during crash recovery, maintenance helpers are explicit no-ops:
shared preload can warm replicated generations, but refresh/maintain/try-maintain
and maintain-due do not rebuild or publish maintenance state while PostgreSQL is
in recovery.
For `sae=true`, no lexical, tombstone, semantic, or repair side generation is
published. Queries pin one checked relation root and consume immutable unified
postings plus their snapshot-visible linked-L0 projection. Maintenance compacts
that logical surface and publishes one descendant COW root. A failure before
the metapage switch leaves the previous root and valid L0 surface authoritative.

`ii42_generation_cache_state_json(...)` is a privileged page-native diagnostic.
It materializes one raw C-state observation and parses every structured field
from that value, so concurrent maintenance cannot mix frontiers within one JSON
result. This is statement-local diagnostic consistency, not a durable index
snapshot or a maintenance fence.
Current readiness comes from the checked root, physical/reachable page closure,
linked active/pending L0, COW semantic debt, optional exact-root/HOT_FOLD
residency, and runtime health. Decoded generation-cache fields are not part of
the product status or a query, maintenance, or readiness authority.

Ordinary v3 semantic readers require the shared runtime for query encoding, but
score relation pages directly through PostgreSQL shared buffers and bounded
page-native scratch. Same-transaction and older-snapshot reads use the same
snapshot-visible linked-L0 projection. No reader waits for, publishes, or
retains a complete unified-delta image, and no miss falls back to a corpus scan.
BM25 helper surfaces likewise preserve current linked-L0 and tombstone
visibility through bounded page-native or lexical mini-index work.
`ii42_index_details(...)` is the structured inspection surface for index
metadata, persisted maintenance state, consistency mode, and active reloptions.
For SAE, `index_bytes` includes the active unified-posting payload. Inspection
reports only the record and byte maintenance targets that can change v3
behavior; retired decoded-overlay controls are absent.

`ii42_index_policy_recommend(...)` returns a structured, index-type-aware
recommendation. SAE supports `balanced`, `query_first`, and
`write_tolerant_query_first`; BM25-only benchmark profiles are rejected rather
than converted into illegal SAE reloptions. Recommendations never change the
index.

`ii42_generation_cache_state(...)` reports the observable immutable
root key and page-native runtime state for one index, including physical root
health, linked-L0 debt, shared-runtime capacity, and whether that exact root or
an optional HOT_FOLD is resident or currently loading. It does not expose
decoded generation descriptors or independent mutation-cache coverage. Use it
for privileged lifecycle diagnostics, not in latency-sensitive query paths.
The shared-preload counters intentionally separate background worker slots from
current phase: `active_background_workers` is the total worker-slot usage,
while `active_preload_workers` and `active_index_maintenance_workers` show
whether active workers are warming resident generations or rebuilding indexes.
`maintenance_last_served_index_oid` and `maintenance_service_count` expose the
database-local fair-service cursor and cumulative successful maintenance
services. They are scheduler diagnostics, not durable index state.
Convergent-v3 diagnostics likewise report current/loading state and entry
counts for the optional shared hot-fold projection. That projection is keyed
by the exact read root and is reconstructed only by maintenance from the
durable lexical-impact fold. A missing projection means exact page-native
fallback, not stale or incomplete index contents.

`ii42_generation_cache_clear()` clears bounded backend workspace and
best-effort volatile exact-root markers, HOT_FOLD projections, failure markers,
interrupted temporary state, old lock files, and shared-runtime registry
entries. It does not modify durable index contents.
Convergent queries expose maintenance debt for worker-owned page warming or
HOT_FOLD republication. Neither route rebuilds index-sized shared state in an
application backend.
It is restricted to superusers because it affects every ii42 index in the
current PostgreSQL cluster.

## Semantic-Enabled Unified Posting Index

`ii42_search(index_name, query_text, k)` is the only product
entrypoint. It encodes the query through the shared runtime and scores the
merged lexical/model posting payload stored in the named index relation. It
never invokes a dense ANN index or an external corpus generation.

The complete deployment sequence is:

```sql
CREATE INDEX docs_body_ii42_idx
ON docs
USING ii42 (body)
WITH (sae = true);

SELECT ii42_index_status('docs_body_ii42_idx'::regclass);

SELECT *
FROM ii42_search(
    'docs_body_ii42_idx'::regclass,
    'semantic retrieval',
    20
);

SELECT ii42_index_drop('docs_body_ii42_idx'::regclass);
```

Full corpus encoding happens inside `CREATE INDEX` and `REINDEX`; ordinary
maintenance completes or compacts only bounded changed state. All encoded
payloads and document authority are owned by the index relation. There is
no separate corpus publisher or semantic lifecycle API.

See [Unified Query API](examples/model-backed-query-api-reference.md) and
[Unified Index Operations](examples/model-backed-operations-guide.md).

## Advanced Diagnostics

These functions are for inspecting planner behavior and index eligibility.
They are not retrieval APIs and should not be presented as part of the
ordinary query flow:

- `ii42_fast_path_advice(index_name)`
- `ii42_fast_path_plan(index_name, explain_plan_json)`
- `ii42_fast_path_explain(index_name, sql_text)`

`ii42_fast_path_advice(index_name)` returns a JSON summary of:

- the index key type
- which predicate/order surfaces are supported
- whether filtered ranked SQL is eligible
- the canonical API
- the recommended SQL filter/order shape

`ii42_fast_path_plan(...)` and
`ii42_fast_path_explain(...)` report whether a concrete plan
actually used:

- a `ii42` index node
- bitmap versus ordered index scan
- `@@` / `@@@`-style match predicates
- `<=>` ordering inside the plan

`ii42_generation_cache_preload(...)` opens the index, validates its current v3
root, warms the manifest-reachable relation pages through PostgreSQL shared
buffers, and records a disposable exact-root marker. A maintenance worker may
also retain an exact-root HOT_FOLD derived from the durable impact fold. BM25
and SAE use the same page-native operation; neither publishes a decoded
generation or independent mutation cache. Posting freshness comes only from
relation-owned pages and linked L0. SAE creation and query fail closed unless
`ii42` was loaded through `shared_preload_libraries` with a positive
`ii42.shared_generation_cache_size`.
Manual preload requires ownership of the target index.

Indexes can also set `auto_preload = <priority>` as a reloption. The default
priority is `0`, which disables automatic preload. Positive priorities are
best-effort hints consumed by the shared-preload background worker; larger
values are attempted first.
Warmup uses `ii42.preload_timer_interval_ms`, drains all currently due
marked indexes per cycle, and is intentionally independent from
`ii42.maintenance_timer_interval_ms` so rebuild throttling does not slow
startup residency.
Automatic rebuilds are separately guarded by
`ii42.maintenance_rebuild_memory_budget`. Maintenance reports
`builder=standard`, `builder=compact`, or `builder=spill` when a rebuild is
admitted. Automatic workers choose `standard` only when
`standard_estimated_bytes <= budget_bytes * 0.60` and the active payload is
below the standard payload cap, choose `compact` only when
`compact_estimated_bytes <= budget_bytes * 0.75` and the active payload is
below the compact payload cap, and otherwise choose `spill` when
`spill_estimated_bytes <= budget_bytes`. If even spill does not fit,
maintenance reports `reason=memory_budget` with the estimate fields and leaves
the readable resident generation in place instead of risking swap pressure.
For an existing page-native v3 index, admission derives BM25 bytes from the
checked reachable root and derives SAE document/mutation workspace from the
live document count and linked-L0 debt; retired metapage lengths are never an
accounting source. First build uses heap size as a conservative proxy because
no published root exists yet.
Explicit `CREATE INDEX` / `REINDEX` uses the same estimates for builder choice,
but falls through to `spill` with a `NOTICE` because the operator asked for a
controlled rebuild.

See [Index Policy](index-policy.md) for consistency modes, maintenance
behavior, and scheduler guidance.
See [Shared Runtime and Residency](shared-generation-cache.md) for process
ownership, large connection-pool deployment guidance, and the shared-preload
arena that is mandatory for SAE.
See [Connection Memory and Index Prewarming](connection-memory.md) for
workspace retention settings, memory sizing, and active warmup examples.
See [Index Parameters](index-parameters.md) for the complete
`CREATE INDEX ... WITH (...)` option reference.

## Policy Recommendation Profiles

Current helper profiles:

- `query_first`
- `balanced`
- `write_tolerant_query_first`

For SAE indexes every accepted profile normalizes to the single `balanced`
eventual policy. BM25 `balanced` and `query_first` recommend `realtime`;
`write_tolerant_query_first` recommends `eventual`. V3 has no per-index rebuild
thresholds.
