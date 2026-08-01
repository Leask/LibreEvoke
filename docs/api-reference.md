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
query wakes maintenance. Debt within `query_overlay_max_*` may also use one
mutation-proportional local lexical mini-index for the current statement;
larger debt remains available through bounded page-native L0 traversal instead
of building an unbounded backend cache.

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
limit, the effective `backlog_record_limit` and `backlog_byte_limit`, durable
semantic-quarantine counts and bytes, whether both counts are exact, oldest
quarantine age, next retry delay, and bounded telemetry for attempts, completed
or retired records, retries, failures, throughput, and the latest error.
Quarantined rows remain lexical-visible but are explicitly non-converged until
semantic completion succeeds or a later update, delete, or rebuild supersedes
their identity. Exact row identities and error metadata are available only to
the extension owner through
`ii42_index_semantic_quarantine_internal(regclass)`.

The reported admission targets are respectively the larger of 4,096 or four
times the effective record threshold, and 64 MiB or four times the effective
byte threshold. Admission is serialized at the physical append boundary, so
concurrent writers may exceed a limit only by the documented one-batch bound.
For SAE indexes, its top-level `delta_pressure` object reports the same
per-index estimate, aggregate active bytes, projected aggregate bytes,
watermarks, projected headroom, and pressure state used by automatic
compaction. BM25-only and unsupported partition-parent statuses return null.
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
For BM25-only indexes, a shared holder may serve lexical and tombstone delta
sections before a later fold. For `sae=true`, no lexical, tombstone, semantic,
or repair side generation is published: queries consume the relation-owned
unified base plus visible unified delta minus tombstones. Maintenance compacts
that logical surface and publishes lexical, semantic, TID-map, carried tail,
and mutable-state metadata together. A failure before the metapage switch
leaves the entire previous base and valid delta surface visible.

`ii42_generation_cache_state_json(...)` is the scheduler-safe form of the
generation-cache diagnostics. Its `shared_holder_effective` object separates
covered debt from publishable debt with `lexical_delta_covered`,
`tombstone_delta_covered`, `lexical_delta_publish_due`, and
`tombstone_delta_publish_due`. Semantic-enabled indexes additionally expose
`unified_delta_covered` and `unified_delta_publish_due`. Shared-preload state
reports `lexical_delta_cache_*` and `unified_delta_cache_*` entry,
current, and loading fields. It also exposes
`covered_delta_query_complete` and `covered_delta_fold_due`: the former means
the shared holder can serve the base plus current delta and tombstone surface
without foreground repair, while the latter means that same query-complete state
has crossed a fold/rebuild threshold and should be converged by background
maintenance. Use these fields instead of inferring work from raw pending
counters: a hot shared holder can have pending tuples that are already covered
by a current shared delta/tombstone generation.
The nested `shared_preload.delta_pressure` object reports the current index
estimate, aggregate active unified-delta bytes, estimated missing-tail bytes,
projected aggregate bytes, high/low watermarks, projected headroom, and the
resulting pressure state. `shared_preload.registry.oversized_identity_entries`
reports the bounded exact identities currently remembered for immediate
SQLSTATE `54000` failure when their compiled payload cannot fit the arena.
The `maintenance.foreground_delta_offload_wakeups` and
`maintenance.foreground_delta_local_builds` counters distinguish shared-holder
publication requests from bounded backend-local lexical delta builds. A single
BM25 query can increment both when it preserves same-query visibility with a
bounded local mini-index while requesting a reusable shared cache for later
queries. Semantic-enabled indexes normally attach only an exact shared unified
delta cache. There are two exact MVCC exceptions: a transaction reading its own
uncommitted writes, and a reader whose older snapshot cannot use the current
shared view. Those readers may retain a bounded transaction-local compiled view
under `TopTransactionContext`. Reuse requires an exact delta identity and
visibility fingerprint; local DML or transaction resolution invalidates it,
and private state is never published to the shared arena. The limits are
`ii42.sae_local_delta_cache_max_records` and
`ii42.sae_local_delta_cache_max_bytes`. The cache-state diagnostics expose its
entry, retained-byte, hit, build, and eviction counters.

All ordinary semantic readers require the shared runtime and arena and wait for
the targeted publisher on a miss. Diagnostics expose
`unified_delta_admission_misses`, `unified_delta_admission_miss_bytes`, and
`last_unified_delta_admission_miss`; admission pressure triggers compaction
rather than a private-cache or corpus-scan fallback.
The same contract applies to field-aware multicolumn text indexes: weighted
field-aware queries attach current shared lexical delta cache and tombstone
entries. Unpublished debt wakes maintenance and, only while it remains within
the explicit query-overlay budget, uses the bounded current-statement fallback.
Raw phrase/boolean helpers use the same covered-delta decision for scalar
text/varchar indexes, so phrase matches from the shared lexical delta cache and
deletions from the shared tombstone entry stay visible without rebuilding the
full corpus or creating a persistent backend-owned lifecycle.
The `int4[]` id/atom retrieval helper follows the same shared lexical-delta
contract for `ii42_query_ids(...)`: hot shared-holder eventual indexes attach a
resident shared id-delta mini-index when available. A miss wakes maintenance
and may use the same bounded current-statement fallback.
Masked token, field-aware, and raw helpers keep the same tombstone and wakeup
contract, but they do not invent weights for fresh delta doc ids outside the
base-sized mask.
`ii42_index_details(...)` is the structured inspection surface for index
metadata, persisted maintenance state, consistency mode, and active reloptions.
For SAE, `index_bytes` includes the active unified-posting payload rather than
only the zero-length lexical payload in the identity-map section. Fields that
do not apply to SAE, including lexical delta-byte, churn, and query overlay
controls, are `NULL` rather than misleading defaults.

`ii42_index_policy_recommend(...)` returns a structured, index-type-aware
recommendation. SAE supports `balanced`, `query_first`, and
`write_tolerant_query_first`; BM25-only benchmark profiles are rejected rather
than converted into illegal SAE reloptions. Recommendations never change the
index.

`ii42_generation_cache_state(...)` reports the observable immutable
generation key and shared-cache state for one index, including DSM descriptor
state, shared-preload arena counters, and whether that specific index
is resident or currently loading in the shared-preload arena. Use it for
debugging shared generation reuse and invalidation, not in latency-sensitive
query paths.
The shared-preload counters intentionally separate background worker slots from
current phase: `active_background_workers` is the total worker-slot usage,
while `active_preload_workers` and `active_index_maintenance_workers` show
whether active workers are warming resident generations or rebuilding indexes.
`maintenance_last_served_index_oid` and `maintenance_service_count` expose the
database-local fair-service cursor and cumulative successful maintenance
services. They are scheduler diagnostics, not durable index state.
For mutable indexes, diagnostics also report lexical and unified delta cache
entry counts and loading/current state. A current unified cache identity covers
the exact relfilenode locator, generation, cache epoch, delta page extent and
counters, and runtime contract signature. These fields are observations of
volatile acceleration state, not a second index lifecycle.
Convergent-v3 diagnostics likewise report current/loading state and entry
counts for the optional shared hot-fold projection. That projection is keyed
by the exact read root and is reconstructed only by maintenance from the
durable lexical-impact fold. A missing projection means exact page-native
fallback, not stale or incomplete index contents.

`ii42_generation_cache_clear()` clears BM25 backend-local cache state and
best-effort volatile shared-generation descriptors, hot-fold projections,
failure markers, interrupted temp descriptors, old lock files, and
shared-preload registry entries. It does not modify durable index contents.
SAE queries republish required mutable state through the bounded shared
publisher; convergent lexical queries expose maintenance debt for worker-only
hot-fold republication. Neither route rebuilds shared state in an application
backend.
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

Corpus encoding happens inside `CREATE INDEX`, maintenance, and `REINDEX`.
All encoded payloads and the TID map are owned by the index relation. There is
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

`ii42_generation_cache_preload(...)` opens the index and warms the appropriate
physical generation. BM25-only indexes can publish their immutable decoded
payload in the shared-memory arena, DSM, or backend-local cache. SAE indexes
warm their identity and unified posting pages in PostgreSQL shared buffers and
record a generation marker in the preload arena; they never materialize an
unused exact-BM25 base cache. When relation-owned unified delta records are
present, a query or preload path may also publish their reconstructible unified
delta cache in the same arena through the bounded publisher. Posting freshness
still comes only from the relation-owned unified delta and tombstones. The
marker and cache are bound to the exact base and delta identity and do not
create another mutation lifecycle. SAE creation and query fail closed unless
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
Explicit `CREATE INDEX` / `REINDEX` uses the same estimates for builder choice,
but falls through to `spill` with a `NOTICE` because the operator asked for a
controlled rebuild.

See [Index Policy](index-policy.md) for consistency modes, maintenance
behavior, and scheduler guidance.
See [Shared Generation Cache](shared-generation-cache.md) for cache tiers,
large connection-pool deployment guidance, and the shared-preload arena that is
mandatory for SAE.
See [Connection Memory and Index Prewarming](connection-memory.md) for
workspace retention settings, memory sizing, and active warmup examples.
See [Index Parameters](index-parameters.md) for the complete
`CREATE INDEX ... WITH (...)` option reference.

## Policy Recommendation Profiles

Current helper profiles:

- `query_first`
- `balanced`
- `small_mixed_churn`
- `heavy_mixed_churn`
- `heavy_insert_skew`
- `longrun_mixed_churn`
- `write_tolerant_query_first`
