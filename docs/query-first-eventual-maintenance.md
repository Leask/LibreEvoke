# Query-First Eventual Maintenance

This page documents the opt-in maintenance policy for large knowledge-base
workloads where query latency matters more than immediate post-write freshness.

The default maintenance mode remains exact. Existing indexes keep the previous
strong behavior unless the new policy is selected explicitly.

For the complete index-parameter reference, see
[Index Parameters](index-parameters.md).

## When To Use It

Use query-first eventual maintenance when:

- the index backs a RAG or AI knowledge-base service
- writes arrive in large batches or long backfills
- short-lived stale search results are acceptable
- foreground queries should not block on index rebuilds
- a separate maintenance job can converge the index afterward

Do not use it when every committed write must be visible to BM25 queries
immediately.

## Knowledge-Base Preset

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
        query_overlay_timeout_ms = 25,
        background_maintain = true,
        background_maintain_cooldown_ms = 60000,
        background_maintain_max_indexes = 1
    );
```

The policy is active only when all of these conditions are true:

- `auto_maintain = true`
- `maintenance_mode = 'query_first_eventual'`
- `stale_queries = true`

This keeps partial configuration from weakening exact behavior by accident.

This parameter bundle is meant for large knowledge-base workloads where reads
and writes must stay fast while the index is allowed to converge shortly after
the write path:

- `foreground_rebuild = false` prevents foreground queries and writers from
  doing full rebuild work.
- `unchanged_update_delta = 'skip'` avoids writing full delta payloads for
  updates where PostgreSQL reports the indexed value as unchanged.
  The skipped unchanged-key debt is aggregated inside the writer transaction
  and flushed to the metapage once before commit, so large non-indexed-column
  backfills do not pay one metapage/WAL update per row.
- `query_overlay_max_records`, `query_overlay_max_bytes`, and
  `query_overlay_timeout_ms` keep small pending deltas visible without turning
  query latency into an unbounded maintenance path.
- `psql_bm25s_try_maintain_index(...)` or
  `psql_bm25s_maintain_due_indexes(...)` can still run from an external
  scheduler when you need time-based wakeups.
- `auto_rebuild_threshold = 50000` gives the policy a visible pending-debt
  scale, but with `foreground_rebuild = false` it does not make foreground
  queries or writers perform the rebuild.
- `background_maintain = true` enables the no-pg_cron path: committed writes,
  VACUUM cleanup, and later queries can wake a bounded dynamic background
  worker.

The preset separates the index lifecycle into three operational paths:

- foreground write path: record pending maintenance, skip unchanged indexed
  payloads when configured, and request a worker only after commit;
- foreground query path: use a bounded overlay when the pending state fits the
  query budget, otherwise return the stable base-index result, and fire a
  cooldown-limited worker wakeup when committed debt is observed;
- background convergence path: a self-triggered worker, pg_cron, or another
  scheduler calls the non-blocking maintenance helpers until the index is fully
  consolidated.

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
- `background_maintain`: `false` by default. Enables self-triggered dynamic
  background maintenance for this opt-in policy.
- `background_maintain_cooldown_ms`: per-backend cooldown before launching
  another fire-and-forget worker.
- `background_maintain_max_indexes`: maximum due indexes a self-triggered
  worker may attempt in one run.

See [Index Parameters](index-parameters.md) for defaults, scoring parameters,
scalar-text tokenization parameters, and exact-mode maintenance thresholds.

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
- optionally wakes a dynamic background worker when committed debt is observed
  and `background_maintain = true`

For unchanged-key updates, `unchanged_update_delta = 'skip'` avoids storing a
delta payload for indexed text that PostgreSQL reports as unchanged. This is
useful for backfills that update unrelated columns on very large tables. Under
the query-first eventual policy, this lightweight debt is batched until commit
before it becomes visible to background maintenance.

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

## Self-Triggered Background Maintenance

When `background_maintain = true`, the extension can converge an opted-in index
without pg_cron:

- `INSERT`, `UPDATE`, and `VACUUM` request a worker after transaction commit;
- BM25 queries request a worker when they observe committed pending debt;
- the request is fire-and-forget and cooldown-limited per backend;
- the worker scans only query-first eventual indexes with
  `foreground_rebuild = false` and `background_maintain = true`;
- each worker uses the same non-blocking `try_maintain` primitive as explicit
  schedulers.

This means an index can still converge after writes stop, as long as later
query traffic reaches the index. If the database has no write, VACUUM, or query
traffic at all, use pg_cron, systemd, an application scheduler, or a future
resident worker to provide a time-based wakeup.

For manual or externally scheduled convergence, prefer the non-blocking helper:

```sql
SELECT psql_bm25s_try_maintain_index('docs_body_bm25_idx'::regclass);
```

For query-first eventual indexes with `foreground_rebuild = false`, this helper
uses staged online-ish maintenance:

- it first builds a replacement payload from a normal MVCC heap snapshot;
- it does not hold the swap lock during the long heap scan and BM25 build;
- it takes a short non-blocking `AccessExclusiveLock` only for the final swap;
- if append-only delta records arrived during staging, it carries that tail
  forward after the swap instead of throwing away the staged payload;
- if the lock is busy, an in-flight writer exists, or the index changed in a
  non-tail-compatible way, it discards the staged payload and returns a
  retryable no-op result;
- interruption leaves the previous valid base index plus maintenance debt.

Use the database-wide helper from pg_cron, a systemd timer, or an application
scheduler:

```sql
SELECT psql_bm25s_maintain_due_indexes(2);
```

## pg_cron Registration

`pg_cron` is optional infrastructure, not a hard dependency of the extension.
The core contract is the SQL helper: do not wait for locks, limit the amount of
work per run, and retry later when the system is busy.

`pg_cron` is a PostgreSQL background worker. It must be preloaded at the
cluster level before SQL scheduling functions are available:

```conf
shared_preload_libraries = 'pg_cron'
cron.database_name = 'postgres'
cron.timezone = 'America/Toronto'
```

If `shared_preload_libraries` already contains other extensions, append
`pg_cron` instead of replacing the list. Changing this setting requires a
PostgreSQL restart.

After restart, create the extension in the database named by
`cron.database_name`:

```sql
CREATE EXTENSION IF NOT EXISTS pg_cron;
```

For a job that runs in the same database where `pg_cron` is installed:

```sql
SELECT cron.schedule(
    'psql_bm25s-maintain-current-db',
    '*/5 * * * *',
    $$SELECT psql_bm25s_maintain_due_indexes(2);$$
);
```

If `pg_cron` is installed in `postgres` but the BM25 indexes live in another
database, use `cron.schedule_in_database(...)`:

```sql
SELECT cron.schedule_in_database(
    'psql_bm25s-maintain-ii_dev',
    '*/5 * * * *',
    $$SELECT psql_bm25s_maintain_due_indexes(2);$$,
    'ii_dev'
);
```

Use one scheduled job per database that contains query-first eventual indexes.
The helper scans only indexes in the database where the job runs.

Monitor jobs and recent runs with:

```sql
SELECT jobid, jobname, schedule, database, username, active
FROM cron.job
ORDER BY jobid;

SELECT jobid, status, return_message, start_time, end_time
FROM cron.job_run_details
ORDER BY start_time DESC
LIMIT 20;
```

Unschedule a job by name:

```sql
SELECT cron.unschedule('psql_bm25s-maintain-ii_dev');
```

Operational notes:

- start with a conservative schedule such as every five minutes and
  `psql_bm25s_maintain_due_indexes(1)` or `(2)`;
- run these jobs on the primary, not on a read-only replica;
- make sure the job owner can execute the maintenance helper and access the
  target indexes;
- if local connection authentication requires a password, configure PostgreSQL
  authentication or `.pgpass` so pg_cron workers can connect;
- if a previous run is still active, pg_cron queues another run of the same
  job instead of running two copies concurrently.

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

After adding staged online-ish maintenance, a follow-up five-run `trec-covid`
gate kept the clean benchmark paths stable against the previous accepted step:

- `psql_bm25s_ids`: build `+1.17%`, average query latency `-4.65%`, qps
  `+4.73%`.
- `psql_bm25s_text`: build `+1.16%`, average query latency `+1.44%`, qps
  `-1.48%`.

The `psql_bm25s_text` p50 moved upward against the immediately previous run,
but remained below the original branch baseline and did not coincide with an
average, p95, or qps regression.

Delta-tail carry-forward was also checked with a local concurrency smoke test:
while staged maintenance rebuilt a 250k-document text-array index, concurrent
inserts generated a tail delta. The maintenance result reported
`carried_delta_records=1`, and the post-swap maintenance state retained that
tail as pending delta for the next convergence pass.

## Future Direction

Delta-tail carry-forward is a targeted improvement to the staged swap path. A
larger storage-format design could make online maintenance closer to
PostgreSQL's concurrent index build by writing shadow generations and publishing
them with a short metadata flip. See
[Online Maintenance Future Plan](online-maintenance-future-plan.md).
