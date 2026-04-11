# Index Policy Draft

This is a temporary design draft for simplifying index maintenance options into
three user-facing policies.

## Policy Mapping

| Policy | Equivalent policy parameters | Optional parameters and defaults |
| --- | --- | --- |
| `realtime` | `consistency = 'realtime'`<br>`foreground_rebuild = true`<br>`background_maintain = false` | `auto_rebuild_threshold = 0`<br>`auto_rebuild_delta_bytes = 0`<br>`auto_rebuild_churn_ratio = 0.0` |
| `auto` | `consistency = 'eventual'`<br>`foreground_rebuild = false`<br>`background_maintain = true` | `query_overlay_max_records = 50000`<br>`query_overlay_max_bytes = 16777216`<br>`query_overlay_timeout_ms = 25`<br>`background_maintain_cooldown_ms = 60000`<br>`background_maintain_max_indexes = 1` |
| `manual` | `consistency = 'manual'` | explicit `psql_bm25s_refresh_index(...)`, `psql_bm25s_maintain_index(...)`, or `REINDEX INDEX` restores freshness |

## Notes

- `realtime` is the strongest consistency policy. Foreground query/write paths
  may perform maintenance work to keep committed writes visible.
- `auto` is the recommended policy for RAG and large knowledge-base workloads.
  It allows short-term stale results and self-triggered background convergence.
- `manual` marks writes stale and returns usable stale results, but never starts
  background maintenance by itself.
- `consistency` is now the only public maintenance consistency switch.
