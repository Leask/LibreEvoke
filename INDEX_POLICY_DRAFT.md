# Index Policy Draft

This is a temporary design draft for simplifying index maintenance options into
three user-facing policies.

## Policy Mapping

| Policy | Equivalent policy parameters | Optional parameters and defaults |
| --- | --- | --- |
| `realtime` | `auto_maintain = true`<br>`consistency = 'realtime'`<br>`foreground_rebuild = true`<br>`background_maintain = false`<br>`unchanged_update_delta = 'record'` | `auto_rebuild_threshold = 0`<br>`auto_rebuild_delta_bytes = 0`<br>`auto_rebuild_churn_ratio = 0.0`<br>`unchanged_update_delta = 'record'` |
| `auto` | `auto_maintain = true`<br>`consistency = 'eventual'`<br>`foreground_rebuild = false`<br>`background_maintain = true`<br>`unchanged_update_delta = 'skip'` | `query_overlay_max_records = 50000`<br>`query_overlay_max_bytes = 16777216`<br>`query_overlay_timeout_ms = 25`<br>`background_maintain_cooldown_ms = 60000`<br>`background_maintain_max_indexes = 1`<br>`unchanged_update_delta = 'skip'` |
| `manual` | `auto_maintain = true`<br>`consistency = 'eventual'`<br>`foreground_rebuild = false`<br>`background_maintain = false`<br>`unchanged_update_delta = 'record'` | `query_overlay_max_records = 50000`<br>`query_overlay_max_bytes = 16777216`<br>`query_overlay_timeout_ms = 25`<br>`unchanged_update_delta = 'record'`<br>`stale_notice = true`<br>`stale_notice_min_interval_ms = 60000` |

## Notes

- `realtime` is the strongest consistency policy. Foreground query/write paths
  may perform maintenance work to keep committed writes visible.
- `auto` is the recommended policy for RAG and large knowledge-base workloads.
  It allows short-term stale results and self-triggered background convergence.
- `manual` tracks writes and returns usable stale results, but never starts
  background maintenance by itself.
- `auto_maintain = false` remains a low-level compatibility escape hatch in
  code, but it should not be documented as a public policy.
