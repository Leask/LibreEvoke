# Index Parameters

`psql_bm25s` exposes index parameters as PostgreSQL reloptions:

```sql
CREATE INDEX docs_body_bm25_idx
    ON docs USING psql_bm25s (body)
    WITH (
        method = 'lucene',
        idf_method = 'lucene',
        k1 = 1.5,
        b = 0.75
    );
```

This page is the compact reference for those `WITH (...)` options. Use it
together with [Supported Input Types](input-types.md),
[Mutable Index Maintenance](mutable-index-maintenance.md), and
[Query-First Eventual Maintenance](query-first-eventual-maintenance.md).

## Recommended Presets

### Default Exact Behavior

For ordinary mutable tables, start with the default policy:

```sql
WITH (
    auto_maintain = true,
    maintenance_mode = 'exact',
    foreground_rebuild = true,
    stale_queries = false
)
```

This preserves strong BM25 freshness for committed writes. Foreground queries
and writers may perform maintenance work when required.

### Query-First Eventual Knowledge-Base Preset

For RAG and AI knowledge-base tables that need fast foreground reads and writes,
but can tolerate short-term stale BM25 results, use the opt-in query-first
eventual policy:

```sql
WITH (
    auto_maintain = true,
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
)
```

This combination is appropriate when the database stores a large corpus and
queries are more latency-sensitive than immediate post-write freshness:

- `maintenance_mode = 'query_first_eventual'` makes the trade-off explicit.
- `stale_queries = true` allows bounded stale results instead of blocking.
- `foreground_rebuild = false` prevents foreground reads or writes from doing a
  full rebuild.
- `unchanged_update_delta = 'skip'` avoids payload work when PostgreSQL reports
  that the indexed value did not change, which is useful for backfills that
  update unrelated columns. Query-first eventual indexes batch this lightweight
  debt until commit instead of updating the metapage once per row.
- `query_overlay_*` keeps small pending deltas useful without letting query
  latency grow without bound.
- scheduled `psql_bm25s_try_maintain_index(...)` or
  `psql_bm25s_maintain_due_indexes(...)` converges the index afterward.
- `background_maintain = true` lets committed write debt and later query
  traffic wake a bounded dynamic maintenance worker without requiring pg_cron.

The `auto_rebuild_threshold` value is intentionally present in the preset, but
it is not what starts background maintenance when `foreground_rebuild = false`.
It remains part of the policy surface and gives a clear pending-debt scale, but
the operational background loop is an explicit scheduler that periodically
calls the maintenance helpers.

Do not use this preset for workloads that require every committed write to be
visible to BM25 queries immediately.

Operationally, this preset splits work into three paths:

- foreground writes record maintenance debt and avoid full rebuild work
- foreground queries use a bounded overlay when cheap, otherwise the stable
  base index
- background jobs converge pending state with non-blocking, retryable
  maintenance

See [Query-First Eventual Maintenance](query-first-eventual-maintenance.md) for
the self-triggered worker loop and optional pg_cron registration examples.

### Manual Refresh

For mostly static indexes that are refreshed by an explicit job:

```sql
WITH (
    auto_maintain = false
)
```

Writes mark the index stale. Run `psql_bm25s_refresh_index(...)` or
`REINDEX INDEX` before serving canonical BM25 queries again.

## Scoring Parameters

These parameters affect the stored BM25 payload. Set them before building the
index. If you change them later with `ALTER INDEX ... SET (...)`, rebuild the
index before relying on the new scoring behavior.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `method` | `'lucene'` | BM25 scoring variant used for term weighting. Supported values are `'robertson'`, `'lucene'`, `'atire'`, `'bm25l'`, and `'bm25+'`. |
| `idf_method` | `'lucene'` | IDF variant. It accepts the same values as `method`. |
| `k1` | `1.5` | BM25 term-frequency saturation parameter. |
| `b` | `0.75` | BM25 document-length normalization parameter. |
| `delta` | `0.5` | Delta parameter used by the BM25L and BM25+ variants. |
| `create_empty_token` | `true` | Adds an empty token for integer-token indexes so empty documents can still be represented consistently. |

## Text Processing Parameters

These parameters apply to scalar `text` and `varchar` indexes, where the
extension tokenizes raw text at the index boundary. Pretokenized `text[]`,
`varchar[]`, and `int4[]` inputs are already token streams and do not need this
index-time scalar tokenizer path.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `text_lowercase` | `true` | Applies Unicode-aware case folding before indexing scalar text. |
| `text_stopwords` | `NULL` | Comma-separated stopword list for scalar text tokenization. `NULL` means no index-level stopword filter. |
| `text_stem_english` | `false` | Applies English Porter stemming to scalar text tokens. |
| `text_fold_diacritics` | `false` | Folds Latin diacritics before indexing scalar text. |

Index-bound query helpers such as `psql_bm25s_query(index_name, ...)` inherit
omitted scalar text options from the named index. Raw SQL expressions outside a
real index scan do not silently discover hidden index reloptions; use the
index-bound helpers when text-processing alignment matters.

## Maintenance Parameters

These parameters control how mutable indexes react to `INSERT`, `UPDATE`,
`DELETE`, and `VACUUM`.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `auto_maintain` | `true` | Enables automatic maintenance tracking for writes. When disabled, writes mark the index stale and explicit refresh is required. |
| `maintenance_mode` | `'exact'` | Selects maintenance semantics. `'exact'` preserves strong freshness; `'query_first_eventual'` enables the stale-tolerant policy when combined with the required safety flags. |
| `auto_rebuild_threshold` | `0` | Pending write/delete count that makes automatic foreground maintenance eligible in exact policies. `0` means no count-based deferral. |
| `auto_rebuild_delta_bytes` | `0` | Pending delta-byte threshold for foreground maintenance in exact policies. `0` disables the byte threshold. |
| `auto_rebuild_churn_ratio` | `0.0` | Pending change count divided by indexed document count. A positive value triggers foreground maintenance when churn reaches that ratio. |
| `unchanged_update_delta` | `'record'` | Controls updates where PostgreSQL reports indexed values as unchanged. `'record'` keeps the conservative delta record; `'skip'` records maintenance debt without storing a full delta payload. Under query-first eventual mode, skipped unchanged-key debt is batched until commit. |

In exact mode, threshold-bounded deferral is still exact because canonical reads
use a bounded base-plus-delta overlay or perform required foreground
maintenance.

## Query-First Eventual Parameters

These parameters are only allowed to weaken foreground read behavior when all
of the following are true:

- `auto_maintain = true`
- `maintenance_mode = 'query_first_eventual'`
- `stale_queries = true`

That explicit three-part gate prevents partial configuration from changing
exact semantics by accident.

| Parameter | Default | Meaning |
| --- | --- | --- |
| `stale_queries` | `false` | Allows the query-first eventual policy to return bounded stale results. |
| `foreground_rebuild` | `true` | Allows foreground writers or queries to rebuild pending indexes. Set to `false` only when a scheduled maintenance path exists. |
| `query_overlay_max_records` | `50000` | Maximum pending delta records that a query may merge inline under the eventual policy. `0` disables inline overlay. |
| `query_overlay_max_bytes` | `16777216` | Maximum pending delta bytes that a query may merge inline under the eventual policy. `0` disables inline overlay. |
| `query_overlay_timeout_ms` | `25` | Best-effort query overlay time budget. If overlay work exceeds the budget, the query returns the base-index result. |
| `background_maintain` | `false` | Enables self-triggered dynamic background maintenance for opted-in query-first eventual indexes. |
| `background_maintain_cooldown_ms` | `60000` | Per-backend cooldown before launching another maintenance worker. This limits repeated fire-and-forget wakeups. |
| `background_maintain_max_indexes` | `1` | Maximum number of due indexes a self-triggered worker may attempt in one run. |

With `foreground_rebuild = false`, foreground reads do not perform long rebuild
work. They either use a bounded overlay or return the stable base index. The
remaining maintenance debt is visible through
`psql_bm25s_index_maintenance_state(...)` and should be converged by:

```sql
-- Automatic, no pg_cron required:
-- enable background_maintain on the index and let committed writes or later
-- queries wake the dynamic worker.
```

```sql
SELECT psql_bm25s_try_maintain_index('docs_body_bm25_idx'::regclass);
```

or, for a scheduler:

```sql
SELECT psql_bm25s_maintain_due_indexes(2);
```

`pg_cron`, systemd timers, and application schedulers are all valid ways to run
that SQL periodically. The extension does not require pg_cron. See
[Query-First Eventual Maintenance](query-first-eventual-maintenance.md) for a
complete pg_cron registration example.
