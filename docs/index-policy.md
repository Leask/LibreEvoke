# Index Policy

`consistency` controls foreground mutation behavior. It does not choose a
different index, scorer, or maintenance implementation.

## Policy Matrix

| Mode | `realtime` | `eventual` | `manual` |
| --- | --- | --- | --- |
| BM25 | Supported; default | Supported | Supported |
| `sae = true` | Rejected | Supported; default | Rejected |

SAE is eventual-only because document inference belongs to shared workers, not
foreground DML.

## BM25 Policies

### Realtime

Use for ordinary mutable tables when newly committed lexical evidence must be
searchable immediately. Writes append exact relation-owned posting changes;
bounded maintenance later improves physical read shape.

```sql
CREATE INDEX docs_body_idx
ON docs USING ii42 (body)
WITH (consistency = 'realtime');
```

### Eventual

Use when foreground write cost matters more than immediate lexical freshness.
The index records durable debt and converges automatically. Reads remain
page-native and MVCC-correct; status exposes outstanding work.

```sql
CREATE INDEX docs_body_idx
ON docs USING ii42 (body)
WITH (consistency = 'eventual');
```

### Manual

Use for static corpora or deployments with explicit refresh scheduling. DML
marks the index stale; automatic due-index discovery does not maintain it.

```sql
CREATE INDEX docs_body_idx
ON docs USING ii42 (body)
WITH (consistency = 'manual');
```

## Semantic Policy

Omitting `consistency` with `sae = true` selects `eventual`:

```sql
CREATE INDEX docs_semantic_idx
ON docs USING ii42 (body)
WITH (sae = true);
```

Foreground semantic mutation does three bounded things:

1. records the exact document version;
2. publishes lexical evidence;
3. records semantic-pending state.

It performs no document inference. The worker then completes a bounded batch,
and later attempts may seal, compact, fold, or reclaim the same relation-owned
state. Lexical and semantic evidence are never published as independent
indexes.

If semantic completion cannot progress, the bounded mutation/admission limits
eventually reject additional work rather than allowing unbounded memory or
storage growth. Existing readable state remains authoritative.

## Automatic Maintenance

The built-in selector orders work by product impact:

1. query-visibility obligations;
2. semantic completion;
3. structural convergence;
4. optional workload folds;
5. reclamation when reader fencing permits reuse.

One attempt publishes at most one bounded action. It captures the current root
and eligible linked-L0 frontier, builds descendants outside authority, then
revalidates before one WAL-logged root switch. Concurrent later commits remain
visible and are not consumed by the older attempt.

Worker hints reduce latency but are not durable authority. Periodic catalog
reconciliation rediscovers automatic-policy debt after restart or lost hints.

## Operator Functions

```sql
SELECT ii42_index_status('docs_body_idx'::regclass);
SELECT * FROM ii42_index_details('docs_body_idx'::regclass);
SELECT ii42_index_policy_recommend(
    'docs_body_idx'::regclass,
    'balanced'
);

SELECT ii42_index_try_maintain('docs_body_idx'::regclass);
SELECT ii42_index_maintain('docs_body_idx'::regclass);
SELECT * FROM ii42_index_maintain_due(4);
```

- Prefer `try_maintain` for unattended work because it does not wait on a busy
  publication boundary.
- Use `maintain` when the caller is allowed to wait.
- `maintain_due` is revoked from `PUBLIC`; run it as a trusted role that owns
  its target indexes.
- `ii42_index_policy_recommend(...)` is advisory and does not mutate options.
  For SAE it always recommends eventual.

The built-in worker already handles automatic policies. `pg_cron` is optional
and useful only when an operator wants an additional time-based wakeup:

```sql
SELECT ii42_index_maintain_due(2);
```

List manual indexes explicitly; they are never selected by `maintain_due`.

## Preload Policy

`auto_preload` is independent from `consistency`:

```sql
ALTER INDEX docs_body_idx SET (auto_preload = 10);
```

It prioritizes best-effort relation-page warmup, exact-root resident-fold
admission, and optional term-local HOT_FOLD work. It does not change freshness,
scoring, or durable state. Eviction may change cold latency only.

Semantic indexes require shared preload for model execution regardless of
`auto_preload`; the option controls proactive warming, not runtime existence.

## `VACUUM`, `REINDEX`, And Drop

- `VACUUM` supplies exact dead-TID retirement. Use
  `VACUUM (INDEX_CLEANUP ON)` when testing immediate retirement convergence.
- `REINDEX` is the explicit whole-corpus rebuild for changed physical options,
  model contract, repair, or operator-requested compaction.
- routine maintenance never silently expands into a corpus scan;
- PostgreSQL `DROP INDEX` removes either BM25 or semantic-enabled index and all
  relation-owned payloads through the ordinary lifecycle.

## Operational Defaults

- Start BM25 with `realtime` unless measured write pressure justifies eventual.
- Use BM25 `manual` only when an external refresh contract is intentional.
- Use the default eventual-only semantic policy; size shared runtime and worker
  throughput from measured completion backlog.
- Monitor `ii42_index_status(...)` for readiness and blocker state, then use
  `ii42_index_details(...)` for diagnosis.
- Treat warm residency as acceleration, never as correctness evidence.

For exact reloptions and GUCs see [Index Parameters](index-parameters.md). For
storage mechanics see [Maintenance Lifecycle](maintenance-lifecycle.md).
