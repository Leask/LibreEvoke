# Maintenance Lifecycle

Every II-42 index has one relation-owned search and mutation authority. BM25
and semantic-enabled indexes share the same page-native root, linked L0,
maintenance selector, COW publication, and reclamation rules.

## Durable Invariants

- One checked metapage selects one COW manifest root.
- Immutable extents, folds, document versions, and linked L0 are relation pages
  covered by WAL.
- Lexical and semantic postings share one atom namespace and publication
  boundary.
- Query backends read the checked root and snapshot-visible L0 through
  PostgreSQL shared buffers.
- Warm markers and HOT_FOLD are disposable acceleration, never authority.
- Routine maintenance is bounded and never scans the complete source corpus.
- Only `CREATE INDEX`, explicit `REINDEX`, or an explicit repair rebuild
  derives all live rows.

Unsafe or incompatible work retries or fails closed. It never publishes a
partial root or falls back to another storage layout.

## Independent Progress Axes

The lifecycle exposes four related but independent states:

1. **Visibility and MVCC correctness** come from the checked root plus the
   snapshot-visible linked L0. A committed row never waits for semantic
   completion, accelerator refresh, or prewarming to become searchable.
2. **Semantic completeness** advances when shared workers replace pending
   identities with model output for the same document version. This is the
   only background transition that adds the configured semantic signal and
   therefore improves the index toward its target ranking contract.
3. **Accelerator freshness** advances when maintenance derives a newer
   immutable baseline from already completed postings. A stale compatible
   baseline remains usable while queries merge post-baseline work. Refresh can
   reduce overlay cost and bounded-approximation drift, but it grants no row
   visibility and never runs model inference.
4. **Warmness and residency** change only where reconstructible query data is
   served from. They affect cold and warm latency, not rows, scores, or
   durable convergence.

These states must not gate each other. Workers may consume CPU, I/O, and the
configured maintenance workspace, so zero resource contention is not a
promise. The contract is behavioral isolation: queries keep a pinned readable
authority, foreground commits keep appending, and a blocked or failed optional
refresh yields without stopping semantic completion or L0 convergence.

## Foreground Mutation

Committed automatic-policy changes append ordered records to linked L0 under
the same root authority.

For BM25, records carry exact lexical change state required by the selected
consistency policy. For semantic-enabled indexes, a new version carries exact
lexical state and semantic-pending identity. Foreground DML performs no model
inference.

Transaction abort, savepoint rollback, and prepared-transaction rollback leave
no visible mutation. Commit makes the new version visible under PostgreSQL
MVCC. Later maintenance consumes each eligible record exactly once.

## Semantic Completion

Shared workers select bounded semantic-pending document versions, encode their
source text, and append matching completion records. Before append and before
root publication, the worker revalidates:

- the current document/version identity;
- the captured root and linked-L0 frontier;
- the model checkout and runtime-contract signature;
- retirement or supersession state.

Stale model output is discarded and retried; it cannot attach to a reused
document slot. Repeated row-local failures enter bounded quarantine while the
row remains lexical-searchable and status remains non-converged.

## Bounded Maintenance Selector

One maintenance attempt chooses at most one bounded action: satisfy a
query-visibility obligation, complete one semantic batch, seal one linked-L0
interval, refresh one semantic accelerator baseline, compact one extent set,
advance one term-local fold, or reclaim retired objects after reader fencing.

Action ordering preserves authority rather than forcing every derived object
to be current. Actionable semantic completion, active-L0 rotation, and a
pending L0 seal precede an accelerator refresh. Corpus-sized accelerator work
uses a separate per-index build lock and releases the urgent maintenance lock
and the worker's cross-transaction discovery reservation before scanning.
Another worker can therefore rotate, seal, complete, compact, or fold newer
authority while the old compatible accelerator plus delta remains queryable.
If those actions change the root, checked accelerator publication loses the
race and abandons its staged pages; a later quiet interval retries from the new
root. This intentionally prefers bounded mutation convergence over completing
an optional derived refresh.

The selector applies urgent state and database-local fairness without creating
separate per-feature schedulers. Worker hints accelerate discovery; periodic
catalog reconciliation guarantees eventual rediscovery after restart or lost
hints.

## COW Publication

Maintenance captures a root and eligible frontier, builds immutable descendants
outside current authority, validates their complete closure, and publishes one
small WAL-logged metapage switch.

- A crash before the switch leaves the old root authoritative.
- A crash after the switch exposes the complete descendant.
- Readers that pinned the old root keep it until query completion.
- Commits after the captured frontier stay in linked L0 for a later attempt.
- A changed root or busy non-blocking fence turns the action into retryable
  work, not mixed-root publication.

## Compaction And Fold

Sealing turns a complete L0 interval into immutable posting extents. Compaction
merges selected extents under fixed input bounds. Term-local fold produces an
exact contiguous read shape for hot or structurally expensive terms.

Folds are derived from durable posting state. A valid fold and its uncovered
tail return exactly the same scores as the fragmented representation. Losing a
fold changes read cost only; it does not require repair.

Compaction can absorb an older per-term fold watermark into a wider segment.
That stale boundary remains valid only when the COW tail descriptor proves the
covered-versus-tail split. Promoting an existing minor fold to a major fold
preserves that authenticated watermark and rewrites no tail extent; advancing
a fold over new extents still requires a current manifest segment boundary.

The optional HOT_FOLD projection is a volatile residency of the durable fold.
It follows the same exactness rule.

## `VACUUM` And Reclamation

Heap MVCC hides superseded and deleted rows immediately. PostgreSQL `VACUUM`
later supplies exact dead-TID decisions to the access method. II-42 records
logical retirement in the same document COW and posting lifecycle.

PostgreSQL may skip an index access method during `VACUUM` when
`INDEX_CLEANUP AUTO` decides cleanup is not yet worthwhile. Query visibility
remains correct through heap MVCC, but exact retirement statistics and physical
page reuse then wait for a later cleanup pass. Operations and qualification
that require immediate retirement convergence must use
`VACUUM (INDEX_CLEANUP ON)`; routine autovacuum may remain adaptive.

Logical retirement and physical page reuse are separate:

- a retired document stops contributing to current search/statistics after the
  retirement publication;
- old pages remain protected while any reader can still reference them;
- ordinary COW replacement is written append-only, without a relation fence;
- overflow publication uses a non-blocking reader fence only to revalidate and
  exchange the root, then releases it before WAL marker/FSM handoff;
- if that fence is busy, maintenance yields and returns its precisely tracked,
  never-published staging pages to the FSM.

Reclamation becomes due when either 16 retired ranges accumulate or their
combined size reaches 8,192 blocks (64 MiB at the standard block size). One
maintenance action returns at most 8,192 blocks to the FSM. This bounds the
short reader-fence interval while a large accelerator replacement converges
over repeated actions instead of monopolizing shared buffers. Pure reclamation
successors inherit a still-current accelerator by authority checksum, so page
reuse cannot force queries back to the exact full-posting route. A small final
manifest range remains below both thresholds.

The worker never reruns a full COW write while holding the reader fence.
Compaction, pending-L0 sealing, document patches, and large accelerator
replacement all stage their complete immutable closure first. The relation
fence covers only the checked root publication. Reclamation-only publication
also prepares its bounded identity manifest first and releases the fence before
marking or exposing returned pages through the FSM.

Because pure reclamation changes only page ownership, not the reachable
posting or document-length authority, publication rekeys root-independent
shared entries such as document lengths, validation state, hot folds, and the
warm marker while the reader fence is held. The pointer-free resident fold
embeds the exact root identity, so it is retired and rebuilt for the successor
generation by the normal auto-preload path rather than being relabelled.
Manifest-changing seal and compaction successors still invalidate exact
manifest projections, including document lengths and the TID lookup. The
worker rebuilds those in the background for the successor. Large indexes
therefore avoid a second document-length cold load after every bounded reclaim
action without allowing diagnostics and query-side root validation to disagree.

The unified warm marker has a narrower serving-authority identity. For an
accelerator query path it authenticates the accelerator directory object and
baseline sequence; otherwise it authenticates the exact manifest and root ID.
A compatible sealed successor keeps the same accelerator marker while exact
manifest projections converge independently. Replacing the accelerator,
changing the exact BM25 root, reindexing, or changing the relation locator
invalidates the marker. Invalid-marker cleanup retires the entry through its
held lease, so a concurrent worker cannot publish a new authority marker and
then have an older observer accidentally remove it.

If two preload attempts meet at the same manifest, the loser observes the
document-length projection as loading and retries instead of publishing an
incomplete unified marker. If publication completes between lookup and reserve,
the loser reattaches the winning entry. This keeps `query_metadata_warm` stable
across worker and operator-triggered preload races.

No query or maintenance path allocates a corpus-sized deleted-row bitmap.

## Build And Repair

Explicit `CREATE INDEX` and `REINDEX` are controlled whole-corpus operations.
They select a standard, compact, spill, or semantic-stream builder according to
input shape and memory admission. Temporary-file-backed builders keep large
posting streams bounded.

Automatic maintenance does not enter this ladder for ordinary convergence. If
an automatic rebuild-like action exceeds
`ii42.maintenance_rebuild_memory_budget`, it preserves the readable root and
reports a blocker instead of forcing host swap.

The semantic query accelerator is durable derived relation data, not another
mutation lifecycle. Publication reads existing completed postings and never
reruns the encoder. Once published, it remains an immutable query baseline
across compatible linked-L0 and sealed successors. Queries reject changed or
retired baseline rows and merge bounded post-baseline posting work. The query
runs the accelerator once. Its extra candidate count is exactly
`min(changed_documents, min(max(k, 64), 4096))`: small requests reserve up to
64 replacements, ordinary requests allow up to one additional `k` window, and
all requests stop at 4,096 extra candidates. Foreground query work therefore
does not grow linearly with accumulated mutation debt. If more high-ranking
baseline rows changed than that bounded headroom can replace, short-lived
result and score drift is part of the declared approximate profile.

A worker builds the replacement against a pinned immutable manifest without
changing foreground authority, then swaps the complete artifact atomically.
Posting and transpose preparation holds neither a transaction ID nor an MVCC
snapshot horizon. Scope preparation reads indexed `INCLUDE` values under a
current MVCC snapshot in batches of at most 256 root documents because
PostgreSQL requires a registered snapshot to fetch external TOAST data. Each
batch releases that snapshot before the next batch, so the corpus-sized pass
does not pin one VACUUM horizon. The bounded publication phase may assign the
short write transaction ID needed for the checked root switch, but it does not
retain a snapshot horizon.
It does not require writers to stop. The worker starts only after observed
active and pending L0 debt is handled, then gives up the urgent maintenance
lock for the complete corpus-sized build. New writes may append and other
workers may advance the root concurrently. The independent build lock prevents
duplicate accelerator scans; the existing baseline and bounded delta overlay
remain the query path until a replacement wins checked publication.

Auto-preload also treats the current readable root independently from optional
accelerator freshness. It first publishes query metadata and warms the bounded
page set for that root, then leaves a maintenance hint for a stale accelerator.
A slow, blocked, or repeatedly raced refresh therefore cannot keep
`query_metadata_warm=false` or make startup query latency depend on rebuild
completion. When an existing accelerator serves
`ready_baseline_delta`, manifest seals preserve its authenticated warm marker;
the preload worker may still refresh current-manifest document lengths and the
TID projection without making foreground readiness flap.

The durable accelerator TID directory describes the immutable baseline, not
later sealed documents. A filtered query attaches it only when that baseline
is current and its visible and slot counts cover the current manifest.
Otherwise the query resolves the current document COW stream exactly while
preload builds a complete shared TID projection in the background. This
prevents post-baseline documents from being omitted without coupling query
availability to preload completion.

Pending L0 still seals before accelerator work, and actionable semantic
completion remains ahead of accelerator refresh. This prevents publication of
a derived baseline that is already known to omit sealed semantic authority.
Convergence assumes maintenance capacity can eventually seal pending debt; if
the write rate permanently exceeds that capacity, linked L0 remains the
availability authority and status stays non-converged rather than claiming a
current accelerator.

The worker estimates document metadata, vocabulary selection, largest-term,
bounded tuplesort, and publication workspace before streaming the sealed root.
It reads one term at a time and spills the document transpose to PostgreSQL
temporary files, so total corpus posting bytes are not resident. If the estimate
exceeds the same maintenance budget it reports `accelerator_memory_budget` or
`accelerator_scope_memory_budget`, preserves the previous baseline, and relies
on normal periodic reconciliation rather than an immediate retry loop.

The accelerator directory records a builder-policy identity and its retained-
document bound. Current policy 7 uses directory v10, signed-int8
forward/transpose format v6, and same-root scope v6 metadata when scope columns
are declared. It keeps at most 64 seed documents per selected term. The default
query path uses a `0.7` cluster heap factor, `64x` candidate headroom, bounded
residual candidates, and cross-term residual accumulation before direct-row
scoring.
This is a bounded candidate surface, not a copy of each source posting list.
A missing or older identity is reported as `stale_policy`, is excluded from
approximate execution, and is replaced by the same worker path.
The old directory and children enter the normal manifest retirement inventory
after replacement. If a fragmented legacy artifact
cannot fit in that bounded inventory, publication briefly takes the existing
reader fence and transfers its old page ranges through the normal FSM handoff.
Small and current artifacts stay on the ordinary lock-light path. Initial
`CREATE INDEX` and `REINDEX` publish only the exact root; they do not retain
corpus-sized build sources to construct this disposable artifact
synchronously.

Cross-term accumulation uses a dense float workspace and is admitted only
inside the 64 MiB query working-set bound (about 16.8 million document slots).
Larger roots or allocation failure automatically use the exact packed scorer.
The bounded summary, graph, sketch, DF-pruning, and semantic-error-budget
variants remain diagnostics because their row-level loss has not passed the
product gate; they are not silently stacked into the default route.

## Restart And Replication

WAL carries relation pages and root publication. Restart rebuilds disposable
worker and residency state from the checked root.

Physical standbys query replayed page-native roots and may prewarm relation
pages. They do not perform primary-side durable maintenance while in recovery.
Promotion resumes normal maintenance from the replayed root and linked L0.

Logical replication copies table rows, not index relations. Build the II-42
index independently on the subscriber.

## Operator Surface

```sql
SELECT ii42_index_status('docs_search_idx'::regclass);
SELECT * FROM ii42_index_details('docs_search_idx'::regclass);
SELECT ii42_index_try_maintain('docs_search_idx'::regclass);
SELECT ii42_index_maintain('docs_search_idx'::regclass);
SELECT * FROM ii42_index_maintain_due(2);
DROP INDEX docs_search_idx;
```

Use `try_maintain` for unattended work and `maintain` when waiting is allowed.
The built-in worker already handles automatic policies; an external scheduler
is optional.

A built-in worker may service several due indexes or several successive
bounded actions for one index during one launch. Every action keeps its own
transaction and repeats candidate selection and non-blocking lock admission.
The launch stops after 256 successful actions or one second of maintenance
work, whichever comes first, and stops immediately when an action cannot make
progress. This avoids one-launch-per-term backlogs after a large compaction
without turning maintenance into an unbounded query competitor.

`ii42_index_status(...)` is safe for routine readiness polling and does not walk
the full relation. Storage qualification uses the extension-owner-only
`ii42_index_generation_audit_internal(...)` explicitly; its cost is
proportional to index size and it should not be placed in dashboards or health
checks.

## Qualification

Release gates cover:

- exact rows, scores, and order against an independent page-native oracle;
- commit, abort, savepoint, two-phase commit, old snapshot, and TID reuse;
- semantic completion, quarantine, retry, and supersession;
- crash/cancel before and after root publication;
- concurrent reader, writer, maintenance, `VACUUM`, and DDL activity;
- page retirement, reader fencing, reuse, and fixed-live-set storage plateau;
- restart, physical replication, standby prewarm, and promotion;
- bounded backend memory and worker-owned model sessions;
- BM25 exactness and performance with semantic mode disabled.

See [Index Policy](index-policy.md), [Shared Runtime And Residency](shared-runtime-and-residency.md),
and [Testing And Validation](testing-and-validation.md).
