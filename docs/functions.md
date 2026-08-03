# Function Index

This is a compact lookup. [API Reference](api-reference.md) is authoritative
for contracts, privileges, and examples.

## Product Functions

| Function | Purpose |
| --- | --- |
| `ii42_search(...)` | Search either BM25 or semantic-enabled II-42 index. |
| `ii42_index_options(regclass)` | Report effective index configuration. |
| `ii42_index_status(regclass)` | Report query readiness and blocker state. |
| `ii42_index_details(regclass)` | Report operator-level physical and maintenance state. |
| `ii42_index_policy_recommend(regclass, text)` | Return advisory BM25/SAE policy options. |
| `ii42_index_refresh(regclass)` | Request explicit index refresh. |
| `ii42_index_maintain(regclass)` | Perform one blocking maintenance attempt. |
| `ii42_index_try_maintain(regclass)` | Perform one non-blocking maintenance attempt. |
| `ii42_index_maintain_due(integer)` | Maintain a bounded set of due owned indexes. |
| `ii42_index_drop(regclass)` | Drop either index mode through one lifecycle. |

SAE is eventual-only. Every function above acts on the same page-native v3
index relation; there is no model-specific search, maintain, or drop API.

## Public Text Utilities

- `ii42_tokenize_text(...)`;
- `ii42_normalize_tokens(...)`;
- `ii42_highlight(...)`;
- `ii42_snippet(...)`.

## BM25 Support Functions

The exact rowset, prepared-query, field-aware, local match/score, composition,
and hybrid function families are owner-only diagnostics. Principal names are:

- `ii42_query_ids(...)`, `ii42_query_tokens(...)`, `ii42_query(...)`;
- `ii42_prepared_query(...)`, `ii42_ranked_query(...)`,
  `ii42_query_prepared(...)`, `ii42_order_tokens(...)`;
- `ii42_field_aware_query(...)` and
  `ii42_field_aware_query_tokens(...)`;
- `ii42_fusion_*` and `ii42_hybrid_*`.

They are revoked from `PUBLIC`, do not replace `ii42_search(...)`, and reject
semantic-enabled indexes where exact-BM25 state would be required.

## Runtime Diagnostics

- `ii42_generation_cache_state(...)`;
- `ii42_generation_cache_state_json(...)`;
- `ii42_generation_cache_preload(...)`;
- `ii42_generation_cache_clear()`;
- `ii42_runtime_service_status()`;
- `ii42_onnxruntime_probe()` and `ii42_onnxruntime_build_info()`.

The `generation_cache` name is retained SQL compatibility. These functions now
describe page-native root/residency and shared-runtime state, not a durable
decoded cache.

All `_internal` functions are implementation boundaries and must remain
unavailable to application roles.
