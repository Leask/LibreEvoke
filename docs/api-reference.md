# API Reference

This page groups the SQL surface by role instead of listing every
function in implementation order.

For the full signature inventory, result types, operational helpers, and
catalog-visible support functions, see [Functions](functions.md).

## Canonical Exact Retrieval

Preferred exact BM25 APIs:

- `ii42_query_ids(regclass, int4[], k, weight_mask)`
- `ii42_query_tokens(regclass, text[], k, weight_mask)`

These are the canonical exact BM25 interfaces and the main performance
path.

For supported source-column types and their trade-offs, see
[Supported Input Types](input-types.md).

They are also the recommended exact retrieval surface for multicolumn
fusion indexes. See
[Multi-Column Fusion Indexes](multicolumn-fusion-indexes.md).

## Raw Query Retrieval

Convenience retrieval over text-backed indexes:

- `text[]`
- `varchar[]`
- `text`
- `varchar`

- `ii42_search(...)`
- `ii42_query(...)`

The optional tail arguments expose explicit query-time normalization:

- `lowercase`
- `stopwords`
- `stem_english`
- `fold_diacritics`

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

These let SQL bind a parsed query configuration to an explicit index
context without changing the canonical execution path.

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
current shared text-delta or tombstone generations are resident, raw queries
attach them and merge/filter results before returning top-k hits. If uncovered
debt is not yet published into the shared holder, the foreground query wakes
maintenance rather than building a large backend-local delta overlay.

When a query supplies `weight_mask`, the mask is defined over the leased base
generation's document ids. Fresh delta documents do not have safe mask entries
yet, so masked queries do not merge write-delta hits. They still apply a current
shared tombstone layer and wake maintenance for write debt, allowing background
convergence to produce a new base generation that callers can mask explicitly.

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
created with `field_aware = true`, generic direct APIs search all fields
with equal weight for token and simple raw term queries. Use
`ii42_field_aware_query_tokens(...)` or
`ii42_field_aware_query(...)` when a query needs custom
field weights or a field subset. The field-aware engine stores
field-scoped terms in one BM25 payload, but it does not implement BM25F
or per-field length normalization. See
[Field-Aware Indexes](field-aware-indexes.md).

For BM25/vector late fusion that keeps vector extensions optional, see
[Hybrid Vector/BM25 Search](hybrid-search.md) and
[Hybrid Fusion Engine](hybrid-fusion-engine.md).

For type-specific usage guidance, see
[Supported Input Types](input-types.md).

Recommended score-carrying SQL surface:

- `ii42_search(...)`
- `ii42_query(...)`
- `ii42_query_prepared(...)`
- `ii42_fusion(left_hits, left_weight, right_hits, right_weight, k)`

These return `ii42_result_hit`, which carries:

- `ctid`
- `doc_id`
- `score`

The intended pattern is to join `ctid` back to application rows when a
query needs both row data and the query-time score.

This is preferred over a hypothetical scalar `score(id)` API because:

- retrieval and scoring stay on the same exact top-k path
- scores remain attached to the current query execution
- SQL avoids row-by-row re-scoring outside the retrieval executor
- planner behavior stays easier to reason about

For limited multi-field or multi-index score fusion, use:

- `ii42_fusion(...)`
- `ii42_fusion_weighted_query(...)`
- `ii42_fusion_field_query(...)`
- `ii42_fusion_query_weighted(...)`
- `ii42_fusion_query_fields(...)`

These helpers return `SETOF ii42_result_hit`. Fusion is post-retrieval
composition of query-scoped hit rows, not a replacement for the
underlying exact retrieval path.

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

## Hybrid Vector/BM25 Fusion

Hybrid fusion accepts generic candidate rows and therefore does not require
`pgvector`, VectorChord, or any vector type at extension install time.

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

The public fusion function is C-backed and is the supported API surface.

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

Use `rrf` as the default for mixed BM25/vector retrieval. Use `score` only
when the application has chosen and benchmarked a normalization strategy.

## Operators

Document predicate:

- `tokens @@ 'query text'`
- `tokens @@@ ii42_prepared_query(...)`
- `tokens @@@ ii42_filter_query(ii42_ranked_query(...))`
- `column @@ 'query text'`
- `column @@@ ii42_prepared_query(...)`

Ordered retrieval surface:

- `ORDER BY tokens <=> ... ASC LIMIT k`
- `ORDER BY token_ids <=> ... ASC LIMIT k`
- `ORDER BY tokens <=> ii42_order_tokens(ii42_prepared_query(...))`
- `ORDER BY tokens <=> ii42_order_tokens(ii42_ranked_query(...))`
- `ORDER BY tokens <=> ii42_order_tokens(index_name, query_text, ...)`

Important:

- `@@` is a boolean document-match predicate
- `@@@` is the prepared-query boolean predicate
- if you want prepared-query filtering and SQL-native ranking together,
  use `@@@` plus `ii42_order_tokens(prepared_query)`
- `@@` is useful for filtering, not for ranking
- for scalar `text` and `varchar`, raw `@@` outside a real index scan
  does not discover hidden index reloptions on its own
- for scalar `text` and `varchar`, `@@@ ii42_prepared_query(...)`
  inherits omitted query options from the named index reloptions
- `<=>` is only true BM25 ordering when PostgreSQL chooses a real
  `ii42` index scan
- if you need the clearest exact BM25 contract regardless of planner
  shape, prefer `ii42_query_tokens(...)` or
  `ii42_query_ids(...)`

## Local Scalar / Token Helpers

These helpers operate on one provided document value at a time. They are
useful for SQL composition, diagnostics, UI rendering, and explicit scalar
text handling outside an index scan. They do not run index top-k retrieval
and should not be used as the primary search path for large tables.

- `ii42_tokenize_text(text, ...)`
- `ii42_normalize_tokens(text[], ...)`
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
- `ii42_highlight(text[], text, ...)`
- `ii42_highlight(text, text, ...)`
- `ii42_highlight(varchar, text, ...)`
- `ii42_snippet(text[], text, ...)`
- `ii42_snippet(text, text, ...)`
- `ii42_snippet(varchar, text, ...)`

Important:

- the local match and score helpers are document-local convenience helpers
- they use the existing local token match/score paths
- they do not access an index payload for top-k retrieval
- they are not the canonical exact BM25 retrieval contract
- wrappers that take `index_name, query_text, ...` are thin convenience
  layers over prepared-query helpers, not a separate scoring model
- when scalar text options are omitted, `index_name` overloads resolve them
  from the named index reloptions and then apply the local helper path

## Introspection and Maintenance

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

`ii42_index_maintain(...)` is intended for scheduled convergence of
pending or stale indexes. It no-ops when no maintenance is needed.

`ii42_index_try_maintain(...)` is the non-blocking scheduler primitive.
For query-first eventual indexes, it builds a replacement payload first and
takes only a short non-blocking swap lock. If the lock is busy, it returns a
retryable no-op result. Append-only delta records created while the replacement
was building are carried forward after the swap; non-tail-compatible concurrent
changes still return a retryable no-op result.

`ii42_index_maintain_due(...)` scans due `eventual` indexes owned by
the current role, then calls the same try-maintenance primitive. It is suitable
for pg_cron, systemd timers, or application schedulers. Its priority surface is
shared-holder aware: semantic shared-resident repair, hot shared-preload debt,
stale/full-fold pressure, lexical publish/delete pressure, record/byte debt,
preload priority, relation size, and OID all feed the ordering.
The same hot-debt rule is used by the built-in C maintenance worker: once a
base generation is already shared-resident, uncovered lexical or tombstone debt
is due even when `auto_preload = 0`. `auto_preload` controls proactive warmup;
it does not suppress convergence for a manually warmed or query-warmed hot
holder entry. The C worker and SQL helper both treat `auto_preload > 0` as an
ordering hint after hot shared-holder repair/publish/fold pressure, not as a
condition for whether hot debt is eligible.
On a standby or during crash recovery, maintenance helpers are explicit no-ops:
shared preload can warm replicated generations, but refresh/maintain/try-maintain
and maintain-due do not rebuild or publish maintenance state while PostgreSQL is
in recovery.
For shared-holder indexes, maintain-due uses the structured covered/publish-due
state below: pending lexical counters that are already served by a current
shared text-delta or tombstone generation do not by themselves make the index
maintain-due. If those covered deltas cross the fold threshold, however,
`covered_delta_fold_due` makes the index eligible for background convergence
without changing foreground query behavior.
Publish-due is intentionally a hot-index signal: the base generation must
already be shared-holder resident before lexical or tombstone debt is promoted
to shared-holder publish work. Cold eventual indexes with small pending debt
remain eligible through stale/full rebuild thresholds, but they are not selected
merely because no shared holder has been loaded yet.
The same rule applies to model-backed semantic delta repair: a durable current
semantic delta is only treated as shared-resident publish-due when the
corresponding ii42 base index is already shared-holder resident. This keeps cold
model-backed indexes from occupying shared arena capacity or worker priority
until they actually become hot.

`ii42_generation_cache_state_json(...)` is the scheduler-safe form of the
generation-cache diagnostics. Its `shared_holder_effective` object separates
covered debt from publishable debt with `lexical_delta_covered`,
`tombstone_delta_covered`, `lexical_delta_publish_due`, and
`tombstone_delta_publish_due`. It also exposes
`covered_delta_query_complete` and `covered_delta_fold_due`: the former means
the shared holder can serve the base plus current text/tombstone delta layers
without foreground repair, while the latter means that same query-complete state
has crossed a fold/rebuild threshold and should be converged by background
maintenance. Use these fields instead of inferring work from raw pending
counters: a hot shared holder can have pending tuples that are already covered
by a current shared delta/tombstone generation.
The `shared_preload.generic_blob_*` fields report model/evidence generation
bytes that live in the shared arena but are not relation-backed BM25 base,
text-delta, or tombstone entries. These counters are the pressure diagnostics
for shared-resident model blobs: unreferenced generic blobs can be evicted when a
hot relation-backed generation needs the arena.
The `maintenance.foreground_delta_offload_wakeups` and
`maintenance.foreground_delta_local_builds` counters distinguish two very
different lexical foreground outcomes: shared-holder resident queries that
defer text/id delta work to maintenance, and bounded backend-local lexical
delta overlay builds used only outside the hot shared-holder path. Model-backed
SAE semantic deltas do not use a caller-backend generation route. Hot
shared-holder deployments should see offload wakeups for uncovered debt but
should not see local-build growth on the same path.
The same contract applies to field-aware multicolumn text indexes: weighted
field-aware queries attach current shared text-delta and tombstone layers, and
only wake maintenance when the debt is not yet published into the shared holder.
Raw phrase/boolean helpers use the same covered-delta decision for scalar
text/varchar indexes, so phrase matches from shared text delta and deletions
from shared tombstone delta stay visible without per-backend overlay rebuilds.
The `int4[]` id/atom retrieval helper follows the same shared lexical-delta
contract for `ii42_query_ids(...)`: hot shared-holder eventual indexes attach a
resident shared id-delta mini-index when available and otherwise wake
maintenance instead of constructing a private backend-local overlay.
Masked token, field-aware, and raw helpers keep the same tombstone and wakeup
contract, but they do not invent weights for fresh delta doc ids outside the
base-sized mask.
`ii42_model_mutable_maintenance_status(...)` mirrors the same lexical/tombstone
readiness under `shared_holder_readiness` for model-backed operational checks.
`ii42_unified_payload_query_by_id(...)` and
`ii42_sae_block_max_query_generation_by_id(...)` also participate in the
generation-table holder contract for research UBMX `block_max` payloads:
they first try to attach resident bytes, then fall back to the durable
generation table row when shared memory is unavailable or not yet populated.
When a holder is available, durable fallback loads publish compact
`evidence_atom`, standalone `block_max`, and UBMX unified generation bytes back
into the shared arena so later pooled backends can attach the serialized
generation instead of reading and parsing the table row independently. Explicit
`ii42_sae_generation_publish_shared(...)` calls validate the payload kind before
publishing: compact evidence generations must use the `EATMH002` magic, and
`block_max` rows must use the standalone compact generation or UBMX unified
payload magic. Invalid rows are left in durable storage but are not admitted to
the shared holder.

`ii42_index_details(...)` is the structured inspection surface for index
metadata, persisted maintenance state, consistency mode, and active reloptions.

`ii42_index_policy_recommend(...)` returns a structured recommendation
for a workload profile. Use it as planning guidance; it does not change the
index.

`ii42_generation_cache_state(...)` reports the observable immutable
generation key and shared-cache state for one index, including DSM descriptor
state, optional shared-preload arena counters, and whether that specific index
is resident or currently loading in the shared-preload arena. Use it for
debugging shared generation reuse and invalidation, not in latency-sensitive
query paths.
The shared-preload counters intentionally separate background worker slots from
current phase: `active_background_workers` is the total worker-slot usage,
while `active_preload_workers` and `active_index_maintenance_workers` show
whether active workers are warming resident generations or rebuilding indexes.

`ii42_generation_cache_clear()` clears backend-local cache state and
best-effort volatile shared-generation descriptors, failure markers,
interrupted temp descriptors, old lock files, and shared-preload registry
entries. It does not modify durable index contents; later readers can rebuild
from the index relation.

## Model-Backed Unified Posting Product

`ii42_model_search(index_name, query_text, k, doc_tids)` is the only public
model-backed query entrypoint. It encodes the query through the shared runtime
service and scores semantic and lexical atoms through one unified posting
index. It does not invoke a separate dense ANN index or the generic
BM25/vector fusion API.

Before routing traffic, inspect:

```sql
SELECT ii42_model_mutable_contract_status('docs_body_ii42_idx'::regclass);
SELECT ii42_model_deployment_status('docs_body_ii42_idx'::regclass);
```

An index with no mutable-only reloptions uses the immutable generation route.
Setting any mutable-only reloption requests the complete mutable lifecycle:
overlay, debt, and identity sidecars; a stable source document-ID column; and
the semantic-maintenance settings. Partial or malformed configuration fails
closed and never silently falls back to immutable search. The stable document
ID must be `NOT NULL`, covered by an immediate one-column unique index, and
must not be changed in place; represent an ID change as delete plus insert.

Use the lifecycle owner for teardown:

```sql
SELECT ii42_model_drop_index('docs_body_ii42_idx'::regclass);
```

This blocking operation drops the relation and atomically cleans sidecar rows
owned by the old index OID and its derived semantic-delta generation. It keeps
the immutable base generation because it may be shared or needed for rollback.
Serialize this operation with other schema DDL on the same index. Plain
`DROP INDEX` is not a complete model lifecycle operation.

See [Model-Backed Query API](examples/model-backed-query-api-reference.md) and
[Model-Backed Operations](examples/model-backed-operations-guide.md) for the
complete contract and deployment sequence.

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

`ii42_generation_cache_preload(...)` opens the index and warms the best
available generation-cache tier for the current deployment. In a configured
shared-preload deployment it can populate the main shared-memory arena before
application traffic reaches an index; otherwise it warms the DSM tier for
share-eligible generations or the selected backend-local path for small indexes.
For model-backed mutable indexes, semantic freshness is tracked by the SQL debt
ledger and converged by the same shared sparse-posting generation path as the
lexical delta/tombstone layers.

`ii42_sae_generation_shared_resident(generation_table, generation_id,
payload_kind)` is a generation-specific residency probe. It returns `false`
when the shared holder is unavailable, the generation is not resident, or the
durable generation row has already been deleted; callers should not treat a
post-cleanup missing row as an error.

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
large connection-pool deployment guidance, and the optional shared-preload
arena.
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
