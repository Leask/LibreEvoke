# Query-First Eventual Maintenance

This page documents the opt-in maintenance policy for large knowledge-base
workloads where query latency matters more than immediate post-write freshness.

The default maintenance mode remains exact. Existing indexes keep the previous
strong behavior unless the new policy is selected explicitly.

## When To Use It

Use query-first eventual maintenance when:

- the index backs a RAG or AI knowledge-base service
- writes arrive in large batches or long backfills
- short-lived stale search results are acceptable
- foreground queries should not block on index rebuilds
- a separate maintenance job can converge the index afterward

Do not use it when every committed write must be visible to BM25 queries
immediately.

## Policy

Enable the policy with:

```sql
CREATE INDEX docs_body_bm25_idx
    ON docs USING psql_bm25s (body)
    WITH (
        maintenance_mode = 'query_first_eventual',
        stale_queries = true,
        foreground_rebuild = false,
        unchanged_update_delta = 'skip',
        auto_rebuild_threshold = 50000,
        query_overlay_max_records = 50000,
        query_overlay_max_bytes = 16777216,
        query_overlay_timeout_ms = 25
    );
```

The policy is active only when both conditions are true:

- `maintenance_mode = 'query_first_eventual'`
- `stale_queries = true`

This keeps partial configuration from weakening exact behavior by accident.

## Reloptions

- `maintenance_mode`: `exact` by default, or `query_first_eventual` for the
  opt-in query-first policy.
- `stale_queries`: `false` by default. Must be `true` before the eventual
  policy may return a bounded stale result.
- `foreground_rebuild`: `true` by default. When disabled under the eventual
  policy, writers and queries leave consolidation work to explicit maintenance.
- `unchanged_update_delta`: `record` by default. `skip` avoids writing delta
  payloads for updates where PostgreSQL reports that indexed values did not
  change.
- `query_overlay_max_records`: maximum pending delta records a query may merge
  inline under the eventual policy. `0` disables inline overlay.
- `query_overlay_max_bytes`: maximum pending delta bytes a query may merge
  inline under the eventual policy. `0` disables inline overlay.
- `query_overlay_timeout_ms`: best-effort time budget for text-like inline
  overlay work. If the budget is exceeded, the query returns the base result.

## Semantics

Exact mode:

- waits for in-flight maintenance to stabilize
- rebuilds or overlays pending state as needed
- preserves exact query semantics for committed writes

Query-first eventual mode:

- avoids blocking on in-flight writers when stale queries are enabled
- uses bounded overlays when pending state is small enough
- returns base-index results when pending state is too large or unstable
- records maintenance debt on the metapage for later convergence

For unchanged-key updates, `unchanged_update_delta = 'skip'` avoids storing a
delta payload for indexed text that PostgreSQL reports as unchanged. This is
useful for backfills that update unrelated columns on very large tables.

## Convergence

Run explicit maintenance when the pending state should be consolidated:

```sql
SELECT psql_bm25s_maintain_index('docs_body_bm25_idx'::regclass);
```

`psql_bm25s_maintain_index(...)` uses the same rebuild path as
`psql_bm25s_refresh_index(...)`, but no-ops when there is no pending or stale
state. The rebuild is PostgreSQL-transactional and WAL-logged; interruption
does not corrupt the index. The visible effect of interruption is that pending
maintenance remains and can be retried.

Inspect current state and policy with:

```sql
SELECT psql_bm25s_index_maintenance_state('docs_body_bm25_idx'::regclass);
SELECT psql_bm25s_index_maintenance_policy_details(
    'docs_body_bm25_idx'::regclass
);
```

## Benchmark Gate

This feature was developed with repeated `trec-covid` medium-dataset runs over
the existing `psql_bm25s_ids` and `psql_bm25s_text` benchmark paths. The final
local run kept the default exact path within normal run-to-run variance:

- `psql_bm25s_ids`: average query latency was lower than baseline; p95 showed a
  noisy single-run increase.
- `psql_bm25s_text`: average, p50, and p95 query latency were all lower than
  baseline.

The important point is that the default exact path does not opt into stale
semantics and did not show a stable regression during the medium benchmark
gate.
