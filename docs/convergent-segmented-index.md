# Convergent Segmented Index

Status: implemented and beta-qualified product architecture

Design version: 1.59

Baseline tag: `ii42-pre-convergent-segments-20260730`

Qualified milestone tag: `csg-beta-arch-1-qualified`

This document is the current design authority for II-42 storage, mutation,
query, and maintenance. It describes one page-native PostgreSQL index that
supports exact BM25 and optional model-generated semantic postings without a
second index, scorer, root, or publication lifecycle.

The completed implementation programme and its detailed acceptance evidence are
preserved in the
[convergent segmented index development record](archive/engineering/convergent-segmented-index-development-record.md).
That archive explains how the design was reached; it is not a second product
contract or an active TODO ledger.

## Product Shape

```text
heap rows
    |
    +-- foreground lexical mutation --------------------+
    |                                                   |
    `-- eventual semantic completion (sae=true) -------+
                                                        v
                                           one linked mutation stream
                                                        |
                                                        v
checked root -> COW identity/catalog -> immutable segments and folds
                                                        |
                                                        v
                                  one exact scorer and top-k
```

### Converged Architecture

```mermaid
flowchart LR
    subgraph foreground["Foreground transaction"]
        CRUD["CRUD commit"]
        L0["Durable linked L0<br/>active and pending frontiers<br/>lexical postings immediately visible"]
        CRUD --> L0
    end

    subgraph maintenance["One shared maintenance scheduler"]
        SCHED["Policy authority"]
        SEM["Semantic completion<br/>changed document version only"]
        SEAL["Rotate and seal"]
        COMPACT["Bounded compaction and<br/>retirement materialization"]
        FOLD["Term-local neutral folds<br/>major and minor prefixes"]
        HOT["Optional epoch-bound impact image<br/>and disposable page warming"]

        SCHED -.-> SEM
        SCHED -.-> SEAL
        SCHED -.-> COMPACT
        SCHED -.-> FOLD
        SCHED -.-> HOT
    end

    SEALED["Sealed immutable extents"]
    MERGED["Compacted immutable extents"]
    ROOT["Checked metapage and immutable manifest<br/>COW term and document directories"]
    STREAM["One logical unified posting stream<br/>folded prefix + immutable extents + exact L0 tail"]
    QUERY["One exact query path<br/>shared resident or page-native<br/>single accumulator + one top-k"]
    ADMIN["Explicit REINDEX or full fold<br/>administrator-only, not required for convergence"]

    L0 -. "pending identity" .-> SEM
    SEM -->|"append exact completion event"| L0
    L0 --> SEAL
    SEAL --> SEALED
    SEALED --> COMPACT
    COMPACT --> MERGED
    SEALED --> FOLD
    MERGED --> FOLD
    FOLD --> HOT

    L0 --> ROOT
    SEALED --> ROOT
    MERGED --> ROOT
    FOLD --> ROOT
    HOT --> ROOT
    ADMIN -.-> ROOT

    ROOT --> STREAM
    STREAM --> QUERY
```

This diagram refines the earlier picture, whose lexical, semantic, compaction,
and fold boxes could be read as independently published query surfaces. Those
labels now describe work or physical read shapes inside one relation:

- semantic completion appends an exact event for the still-live document
  version to the same linked mutation stream;
- sealing, bounded compaction, neutral fold, and optional impact
  specialization are selected by one maintenance scheduler and published
  through one checked manifest lineage;
- readers pin that root and compile its folds, immutable extents, and active
  tail into one logical posting stream consumed by one accumulator and one
  top-k;
- workload convergence requires only selected hot term-local folds. A full
  folded image is an explicit administrative operation, not a normal worker
  stage or a prerequisite for peak performance on the observed working set.

The relation is always queryable from its checked root. The exact route sees
fresh lexical changes immediately through linked L0; a compatible bounded
accelerator may temporarily omit post-baseline rows. Shared workers complete
semantic postings, seal bounded immutable segments, compact selected extents,
build query-heat-guided folds, and reclaim fenced pages. Maintenance therefore
moves the index from correct-but-fragmented to correct-and-read-optimized
without a whole-corpus rewrite.

## Product Invariants

- One `USING ii42` relation owns lexical and semantic postings, document
  versions, mutation debt, convergence state, and reclamation evidence.
- One checked manifest lineage is the durable publication and rollback
  authority.
- Foreground DML is independent of corpus size. Semantic-enabled writes are
  lexical-first and never run document inference.
- Exact query modes remain exact across active L0, immutable segments, folds,
  compaction, restart, and replication. Default accelerator-backed semantic
  queries may keep using a compatible published baseline while newer delta
  work converges; returned rows are current-snapshot valid, but post-baseline
  matches may be temporarily absent.
- Ordinary maintenance is proportional to selected changed documents, terms,
  segments, or retired ranges. Only `CREATE INDEX`, explicit `REINDEX`, or
  explicit repair may derive the complete corpus.
- Relation pages and PostgreSQL shared buffers own corpus data. Model sessions
  and runtime queues are shared-worker state; application backends retain only
  bounded query or transaction scratch.
- BM25 and semantic-enabled indexes expose the same status and maintenance
  APIs, and both use PostgreSQL `DROP INDEX`. BM25 retains its ordinary
  index-scan surface; semantic ranking is planner-visible through scalar
  `ii42_query(...)` overloads and also has an explicit
  `ii42_query(..., k, ...)` hit API.
- SAE predicate-defined top-k accepts ordinary PostgreSQL predicates through
  one `CustomScan`. Structured JSON predicates and statement-local heap TIDs
  remain compatibility inputs to the same page-native scorer. A root-scoped
  TID directory is derived in the existing
  shared preload arena; `auto_preload` prepares it for large page-native roots.
  SAE indexes may declare non-scoring `INCLUDE` columns whose exact
  `eq`/`in`/`range`/`overlap`/`ilike` scope postings are published in that same
  checked root. A compatible older scope remains available across linked L0
  and sealed successors: II42 ranks inside that baseline, rechecks candidate
  heap rows under the statement snapshot, and lets newly matching delta rows
  wait for convergence. Fully scope-backed structured requests remain bounded
  and may return fewer than `k` after recheck; planner-native SQL retains its
  complete visible-subset fallback. Filtered scoring chooses a same-root
  forward, transposed, or exact filtered block-major view according to subset
  shape and accelerator policy. The resident fold remains the unfiltered peak
  path; filtered execution does not create another generation, worker, or
  reclamation authority.

## Current Beta Boundaries

The current release deliberately keeps the following limits:

- semantic-enabled mutation is eventual-only; pure BM25 retains realtime,
  eventual, and manual policies;
- partitioned-parent global ranking is unsupported;
- row-level security is unsupported because a caller-supplied TID set is not
  an enforceable policy boundary;
- structured filters use same-root scope postings for eligible declared
  `INCLUDE` columns; other operations use PostgreSQL metadata indexes and
  bounded TID batches;
- PostgreSQL parallel heap build, parallel AM scan, and parallel VACUUM
  discovery are future scale work, not correctness dependencies;
- physical standbys replay relation state but must provision the same external
  model checkout and contract independently;
- an unseen cold term may traverse a bounded number of fragments before
  workload convergence builds its read-optimized fold.

## Implementation Organization

Implementation modules follow authority boundaries rather than introducing
service or repository abstractions: options, checked metadata/root, build,
mutation, maintenance locking and selection, semantic completion, reclamation,
scan, shared preload/runtime, and SQL control. Behavior-preserving extraction
from the remaining access-method orchestration may continue, but it must not
create another root, lifecycle, scorer, scheduler, or API.

The absence of parallel build/scan is an explicit beta boundary. It should be
addressed only after profiling demonstrates that shared-runtime batching and
the current bounded maintenance actions no longer meet the intended scale.

## Product Goal

Normal index maintenance must never require a complete corpus scan, complete
posting rebuild, or re-encoding of unchanged documents.

Fresh committed lexical changes must be searchable immediately through an
exact route. Model-backed indexes keep eventual semantic completion: foreground
writes publish lexical evidence and semantic work identity, while the shared
worker encodes changed documents later. A bounded accelerator may continue
serving a compatible older baseline while this work converges.

The index may temporarily search a bounded number of immutable posting
fragments. Background maintenance converges those fragments into increasingly
read-optimized forms. Query-heat-guided fold compiles the active working set
into contiguous read surfaces. When the corpus becomes quiescent and
maintenance catches up, hot query paths must be equivalent in result and
performance to the current fully folded index. Normal background convergence
does not require folding every cold term or rewriting the complete corpus.

Result equivalence and performance equivalence are separate guarantees.
Fragmented, folded, and specialized surfaces are mathematically exact at all
times. Peak-performance equivalence applies to the observed working set after
background convergence. Without folding every posting key, an unseen cold
query necessarily retains the bounded fragment-traversal cost on its first
use; no metadata or cache policy can remove that lower bound.

The performance contract has three observable states:

| State | Lexical visibility | Semantic visibility | Read shape | Performance contract |
| --- | --- | --- | --- | --- |
| freshly committed | immediate through active L0 | matching document version may be pending | inherited fold plus active/pending tail | exact lexical results with bounded temporary read amplification |
| structurally converged | sealed and retirement-corrected | completed or explicitly quarantined within its freshness SLA | bounded immutable extents, with inherited folds where available | bounded worst-case fanout without a corpus rewrite |
| workload converged | unchanged | unchanged | hot neutral folds, eligible impact specialization, and warmed blocks | current contiguous/folded peak for the observed working set |

The transition between these states is monotonic in correctness. A faster
surface may lag, be evicted, or fail to build, but a committed lexical fact
cannot disappear and a stale semantic completion cannot become visible.
Publishing or advancing a fold is therefore a latency-only transition. It
must preserve the exact posting multiset, score, tie order, and top-k for every
snapshot that can select the new root. The worker may decline a fold whose
benefit is uncertain, but it may never publish an approximate fold to recover
speed.

The product remains:

- one PostgreSQL index relation;
- one public SQL lifecycle;
- one query scorer and one top-k;
- one unified posting namespace for `sae = true`;
- no VectorChord, ANN, or external BM25 side index.

## Four Convergence Clocks

The product has one lifecycle and one manifest, but four independent progress
clocks. Keeping them separate prevents optional optimization from blocking
availability:

1. **Lexical visibility** advances at commit. The active L0 is a durable query
   surface for an inserted or replacement version; no model inference or fold
   is on the foreground write path. PostgreSQL MVCC hides superseded and
   deleted heap versions immediately. Their contribution to corpus statistics
   is removed when VACUUM publishes the exact retirement.
2. **Semantic freshness** advances when the shared worker completes or
   quarantines exact document-version fingerprints. A model backlog may reduce
   semantic freshness, but cannot hide committed lexical evidence.
3. **Structural boundedness** advances through L0 sealing, retirement
   materialization, bounded segment compaction, and mandatory term-local fold.
   It protects space, fanout, and worst-case latency without scanning the
   corpus.
4. **Hot-path performance** advances through optional neutral fold,
   statistics-epoch impact specialization, and disposable page warming. It
   consumes only residual capacity and may lag indefinitely without changing
   results.

These are not four index states or four query engines. A reader pins one root
and consumes one logical posting stream. Until a hot prefix is folded, the
stream is represented by bounded immutable extents; after publication it is
represented by one compiled prefix plus the exact tail.

After VACUUM has materialized every globally dead indexed tuple, visible
document count, total field length, per-term live document frequency, and
retirement correction are exact in the pinned manifest, COW directories, and
linked-L0 overlay. Only a faster representation of those facts may then be
delayed. Before that retirement boundary, heap MVCC still makes returned rows
exact, but a superseded or deleted version can temporarily contribute to BM25
corpus statistics and therefore to scores and rank. The v3 operator contract
reports this as `retirement_statistics = vacuum_convergent`.

This is gradual convergence through the existing lifecycle, not another
statistics tier. `ambulkdelete` publishes exact retirement records and marks
the same coalesced maintenance hint after commit. The existing database-local
worker then seals, compacts, and reclaims those records through the normal
manifest lineage. Periodic catalog reconciliation recovers a missed hint after
restart or hint overflow. Short-lived score drift before VACUUM is therefore
allowed; after retirement publication, correctness and later physical cleanup
converge without a full rebuild or a second worker authority.

This boundary follows PostgreSQL's
[index access-method API](https://www.postgresql.org/docs/18/index-api.html):
`aminsert` receives the replacement tuple and its new TID, but not the old
indexed tuple. During VACUUM, `ambulkdelete` receives a callback that identifies
whether an indexed TID is globally dead; the access method must visit its own
authoritative document records to call it. II-42 does not recover the missing
predecessor through a heap-wide foreground scan, an executor-private hook, or
an automatically installed trigger. Once the retirement is present, a
statistics change selects neutral exact BM25 scoring and merely makes an old
impact-specialized image ineligible.

## Non-Goals

This design does not:

- perform model inference in foreground writes for eventual indexes;
- run an independent top-k per segment and merge segment result lists;
- preserve experimental intermediate storage formats;
- promise immediate semantic completeness without foreground inference;
- replace PostgreSQL MVCC, WAL, relation locking, or physical replication;
- embed Tantivy, Lucene, or another complete search engine.

## Why Convergence Is Segmented

A replacement-generation index can make a mutation delta exact, but its final
maintenance step still rewrites the complete base when only a small set of
documents changed. Global BM25 statistics also make precomputed generation
impacts appear invalid whenever corpus statistics move.

II-42 avoids that rewrite by separating durable logical evidence from derived
read shapes. Changed posting facts append once. Global statistics remain
checked root metadata. Immutable segments preserve exact neutral evidence,
while bounded COW directories, compaction, and term-local folds progressively
improve locality. A fold can therefore be replaced without republishing
unchanged documents or changing the score contract.

## Evidence Behind The Design

The design deliberately borrows mechanisms, not complete engines.

### Incremental inverted indexing

Asadi and Lin's
[Fast, Incremental Inverted Indexing in Main Memory for Web-Scale Collections](https://arxiv.org/abs/1305.0699)
shows that discontiguous posting fragments need not imply unbounded query
regression. Grouping a bounded number of small posting segments provided query
performance statistically indistinguishable from fully contiguous lists in
their experiments. This supports a bounded extent chain per term and
background coalescing rather than one permanent per-run query. Their
term-local flush and geometrically growing colocation buffers also show that
locality should be improved where a posting list grows, instead of repeatedly
reorganizing the whole index. Their experiments found that a modest
colocation group of `32` posting blocks reached the fully contiguous
performance interval. That value is evidence for the principle, not an II-42
constant; II-42 keeps its own measured four-extent soft and eight-extent hard
limits. More importantly, physical block transitions and cache locality are
the performance variables, not abstract segment count alone. II-42 therefore
keeps extent count as a hard safety bound but uses measured page/object
transitions, bytes scanned, and pruning slack when deciding whether an
optional workload fold is worth its rewrite cost.

Moffat and Mackenzie's
[Efficient Immediate-Access Dynamic Indexing](https://arxiv.org/abs/2211.06030)
shows a two-phase principle that matches II-42: incoming documents can be
immediately searchable in an extensible representation and later converted
into a conventional static representation. II-42 extends this with PostgreSQL
MVCC and asynchronous semantic completion. Their periodic collation experiment
is especially relevant: reordering fixed posting blocks by term preserved the
dynamic index's contents and extensibility, while substantially reducing cache
misses and conjunctive latency. Their implementation pauses ingestion during
collation. II-42 instead rotates the active L0 and builds copy-on-write folded
prefixes from an immutable sequence range, so foreground writes continue into
a new active L0. Their larger-system dynamic/static shard result fusion is not
adopted: II-42 retains one term directory, one score workspace, and one top-k.

Rule et al.'s
[Fast, Compact, Immediate-Access Indexing for LSR Systems](https://jmmackenzie.io/pdf/rm26-ecir.pdf)
extends the immediate-access linked-block design to learned sparse retrieval.
Its term upper bounds and MaxScore traversal materially reduce dynamic query
latency, while its full-collection results also show that an unrestricted
dynamic learned-sparse tier remains slower than a static optimized index.
II-42 therefore stores safe extent/block upper-bound ingredients, uses them
for one global pruning loop, and keeps the fresh fragmented tier bounded. It
does not treat dynamic blocks alone as the final quiescent read shape.

[Faster Learned Sparse Retrieval with Block-Max Pruning](https://arxiv.org/abs/2405.01117)
shows that learned-sparse score distributions benefit from range/block
upper-bound processing designed for that representation rather than from
blindly reusing a lexical WAND layout. II-42 transfers the safe-pruning
principle, not the paper's complete hybrid forward-index implementation.
Every sealed lexical-neutral, semantic-impact, and specialized-impact block
therefore carries a conservative bound appropriate to its scoring kind. The
query executor first aggregates every run contribution into a safe global
block bound, orders blocks by descending bound, and uses the growing top-k
threshold for exact early termination. Lexical blocks use a corpus-wide COW
length summary for the cheap ordering bound and resolve the tighter block
summary only when that block can still enter top-k. This is the same
coarse-to-fine principle used by BMP implementations such as PISA, adapted to
II-42's page-native scorer and PostgreSQL visibility contract.

All runs still feed one global candidate schedule, accumulator, and top-k; the
executor must not run one pruning loop or result heap per segment. Bounds may
be loose while a tail is fresh, but they may never underestimate a possible
score. Optional fold admission accounts for the candidate work caused by loose
bounds, so repeated expensive tails become read-optimization candidates
without making a query perform synchronous maintenance.

Asadi, Lin, and Busch's
[Dynamic Memory Allocation Policies for Postings in Real-Time Twitter Search](https://arxiv.org/abs/1302.5302)
models fragmented-list read cost as sequential scan work plus pointer-follow
and cache-miss work. Its increasingly sized, pool-backed slices reinforce
II-42's separation between a cheap append representation and a
locality-optimized read representation. II-42 does not copy its allocator:
PostgreSQL pages, WAL, and MVCC remain authoritative. The transferable
principle is to bound fragment transitions per term and spend relocation work
where measured query traffic pays those transitions.

Twitter's
[Earlybird](https://cs.uwaterloo.ca/~jimmylin/publications/Busch_etal_ICDE2012.pdf)
demonstrates single-writer, multiple-reader immediate-access indexing under
concurrent query load. It also shows that atomic replacement is not the only
safe publication model. II-42 obtains reader stability through immutable
manifests and PostgreSQL snapshots rather than Earlybird's reverse-time
in-memory layout.

Lester, Moffat, and Zobel's
[Fast On-Line Index Construction by Geometric Partitioning](https://doi.org/10.1145/1099554.1099739)
supports geometrically sized partitions. Size classes bound the number of
simultaneous runs while avoiding repeated full rewrites.

### Segment lifecycle and merge policy

[Tantivy](https://github.com/quickwit-oss/tantivy) validates immutable segment
publication and background merge as a practical indexing lifecycle. Its
writer publishes new immutable segments through one atomic metadata update,
readers retain immutable segment snapshots, and background threads merge
segments. Its query engine reads per-segment postings and aggregates global
BM25 statistics. II-42 borrows publication, snapshot, and merge scheduling,
but does not adopt independent segment readers as the logical query
architecture or perform per-segment top-k. It keeps one global term directory,
one score workspace, and one top-k. Tantivy's log merge policy contributes the
similar-size merge rule and deletion-density trigger, not the read
architecture.

[Lucene TieredMergePolicy](https://lucene.apache.org/core/10_4_0/core/org/apache/lucene/index/TieredMergePolicy.html)
supports selecting similarly sized segments, bounding segments per tier, and
avoiding over-large merges. II-42 uses the same scheduling principle with
relation-local PostgreSQL pages.

[Lucene's merged-segment warmer](https://lucene.apache.org/core/10_2_0/core/org/apache/lucene/index/IndexWriter.IndexReaderWarmer.html)
shows a useful publication detail: a replacement immutable read surface may
be initialized before readers switch to it. II-42 applies that only to
optional hot folds. The prior fold remains authoritative while a replacement
is built and selectively prefetched; the COW term root is published only
after validation. Warming is bounded and disposable, and a failure to warm
cannot delay structural convergence or change query correctness.

[dLSM](https://arxiv.org/abs/1606.02015) shows why persistent hot read
surfaces and volatile cache residency must remain distinct. Its compaction
buffer presents a comparatively stable view of frequently compacted data so
background movement does not continuously invalidate useful cache contents.
II-42 does not add a second lookup index or copy dLSM levels. It applies the
same principle per posting key: the checked neutral fold is the stable
manifest-reachable view, while shared-arena and PostgreSQL-buffer residency
are disposable. New writes append an exact tail instead of invalidating or
rewriting the stable prefix.

[HotRAP](https://www.usenix.org/conference/atc25/presentation/qiu) adds a
second useful distinction: hotness can be tracked and acted on at a finer
granularity than an entire file or level. II-42 applies that idea to posting
keys rather than key-value records. A bounded decayed heat table may retain or
promote selected term/atom folds without dragging unrelated cold keys into the
rewrite. Unlike HotRAP's foreground read-promotion path, II-42 query execution
only records bounded telemetry. Fold construction and publication remain
worker-only so a first cold query cannot inherit maintenance latency.

[WiSER](https://www.usenix.org/conference/fast20/presentation/he) shows that
prefetch and read layout can materially improve an inverted index on a
storage hierarchy. II-42 borrows only the measured prefetch principle:
selected fold pages may be warmed before publication, but cache residency is
not durable authority and never changes ranking.

[Constructing and Analyzing the LSM Compaction Design Space](https://arxiv.org/abs/2202.04522)
separates compaction into trigger, layout, granularity, and data-movement
policy. II-42 makes those choices explicit:

- triggers are L0 size/age, extent fanout, retirement density, free-page
  pressure, and measured query heat;
- layout is immutable size-tiered segments plus optional term-major folded
  projections;
- correctness compaction operates on selected whole segments, while locality
  fold operates on selected term prefixes;
- data movement combines similarly sized segments and never repeatedly folds
  the largest stable corpus for small writes.

[Jungle](https://www.usenix.org/conference/hotstorage19/presentation/ahn)
is adjacent rather than an inverted-index design, but its combination of
log-structured ingestion with copy-on-write tree metadata supports the same
separation used here: append immutable data cheaply, update only bounded
metadata paths, and move between write-optimized and read-optimized shapes
without replacing the complete dataset. II-42 applies that mechanism to a
term directory and exact posting folds, not to a generic key-value lookup.

[SILK](https://www.usenix.org/conference/atc19/presentation/balmau)
shows that foreground tail latency depends on scheduling, not only on the merge
policy. Its opportunistic bandwidth, low-level work priority, and preemptible
compaction support II-42's separation of mandatory structural work from
optional workload fold. II-42 applies that principle to one PostgreSQL
relation: query inference and structural safety have reserved capacity, while
fold consumes only measured residual headroom.

PostgreSQL GIN's
[fast-update pending list](https://www.postgresql.org/docs/current/gin.html#GIN-FAST-UPDATE)
is a useful warning. A temporary unsorted pending list improves writes but
eventually slows every query and can force a foreground cleanup spike. II-42
therefore makes flushed L0 data a durable first-class segment, enforces a hard
query-fanout bound, and never performs compaction in the foreground mutation
that crosses a threshold.

### Virtual global order

[REMIX](https://www.usenix.org/conference/fast21/presentation/zhong) records a
global logical order over multiple immutable LSM files to avoid repeated
on-query merge work. Its data structure is not an inverted index, but the
principle motivates II-42's virtual-contiguous term directory: fragments
remain physically segmented while the reader sees one ordered posting stream.

Related dynamic-list work includes IBM's
[Incremental Updates of Inverted Lists for Text Document Retrieval](https://research.ibm.com/publications/incremental-updates-of-inverted-lists-for-text-document-retrieval)
and
[Extensible Arrays for Dynamic Inverted Indexes](https://jmmackenzie.io/publication/adcs22/).
They reinforce separating update-friendly and read-optimized representations
without making either representation a second product index.

The query-log literature on
[inverted-list caching](https://www.cs.cmu.edu/~zhuyund/papers/ECIR_2018_Dai.pdf)
supports using query frequency relative to list cost rather than frequency
alone. II-42 does not cache query results or make a volatile cache
authoritative. It uses bounded heat and measured traversal cost only to choose
which exact term prefixes are worth materializing persistently.

Together these results imply a three-part policy rather than a binary choice
between one static image and permanently fragmented segments:

1. make new postings immediately searchable in a bounded append shape;
2. group recent fragments geometrically without rewriting the stable large
   prefix for every update;
3. compile and warm the observed hot working set only when the expected query
   savings repay rewrite and cache-displacement cost.

Tantivy supplies the immutable publication and background-merge precedent;
FIII and immediate-access indexing supply the grouped-fragment locality
precedent; dLSM supplies the stable-hot-surface precedent; SILK supplies the
resource-isolated scheduling precedent. None requires II-42 to adopt
per-segment top-k or a second index lifecycle.

## Core Invariants

The following invariants are release gates, not implementation preferences.

### Logical posting invariant

For snapshot `S`, term `t`, and active manifest `M`:

```text
visible_postings(t, S, M)
    = major_fold(t, <= M.major_coverage)
    + minor_fold(t, (M.major_coverage, M.minor_coverage])
    + visible_tail_extents(t, after=M.minor_coverage)
    - visible_retirements(t, S)
```

Each live document version contributes at most one returned posting per term.
Heap MVCC cannot return both a superseded and replacement document version.
After VACUUM retirement closure, only the replacement contributes to live
corpus statistics as well. When no minor fold exists,
`minor_coverage == major_coverage` and its term is empty. Every nonempty
component spans a disjoint sequence interval ending at a complete
immutable-extent boundary.

### Fold invariant

Compaction and fold change physical representation only:

```text
score_before(query, snapshot) == score_after(query, snapshot)
rank_before(query, snapshot)  == rank_after(query, snapshot)
```

This equality includes ties, TID identity, BM25 statistics, semantic impacts,
and top-k output. A fold that cannot prove the invariant is not publishable.

### Fold inheritance invariant

A neutral fold is a persistent reduction of one term's globally safe immutable
event interval, not a snapshot of the whole corpus and not a query-result
cache. For term `t`, stable major coverage `c0`, and optional minor coverage
`c1`:

```text
postings(t, S)
    = reduce(
        major_fold(t, <= c0),
        minor_fold(t, (c0, c1]),
        visible_events(t, > c1, S)
      )
```

An append-only UPSERT, RETIRE, semantic completion, or quarantine after `c1`
does not invalidate either neutral fold. It becomes part of the exact visible
tail. A descendant manifest inherits both fold intervals until a newer minor
or major fold for the same term is atomically published. Promoting
`major + minor` changes only physical grouping. Only a contract change
invalidates a neutral fold; a lexical statistics-epoch change invalidates only
its optional impact-specialized derivative.

### Fold boundary invariant

A term-local coverage sequence is also a physical extent boundary. For
published neutral folds `F0(t, c0)` and optional `F1(t, c0, c1)`:

```text
every major source extent.max_sequence <= c0
every minor source extent is wholly inside (c0, c1]
every retained tail extent.min_sequence > c1
```

No retained extent may straddle either coverage boundary. This avoids adding a
sequence number to every posting solely to split a compacted run at query
time. A fold builder therefore chooses `c0` and `c1` only from complete
immutable extent boundaries.

Whole-segment compaction must preserve this property for every folded term it
touches. A candidate that would create one run spanning either coverage
boundary must atomically split its replacement at the existing boundary,
advance or promote that term's fold through the selected immutable range, or
defer and choose another bounded candidate. It may not silently invalidate a
fold or expose both its compiled interval and covered source postings. Old
snapshots retain the old COW root and read plan; new snapshots see the
replacement folds and tail together.

Selection first searches the already loaded compaction range for a smaller
legal contiguous subrange. If every useful subrange still straddles a fold,
the worker retains the first conflicting term and the original candidate's
complete end boundary. It advances only that term to the boundary under the
normal eight-segment/64-MiB action budget, then retries compaction in a later
round. A lexical-impact tail that requires a statistics-epoch fold, or a tail
larger than the hard action budget, is reported as explicit bounded
backpressure and is not requeued as an immediately runnable action.

### Publication invariant

Readers select exactly one immutable manifest. Every referenced segment,
statistics epoch, model contract, term directory, and folded-image watermark
belongs to that manifest. Partial publication is impossible.

### Foreground work invariant

An ordinary mutation performs work proportional to the changed row and its
lexical postings. It does not scan existing index segments, run model
inference in eventual mode, or wait for compaction.

Reusable document-slot allocation obeys the same bound. The read root stores a
monotonic `reusable_document_slot_cursor`; one foreground UPSERT reads the
current maintenance manifest and follows at most one fixed-depth document-COW
path at or above that cursor. It never materializes either linked-L0 frontier
or scans reusable capacity. A successful claim advances the cursor in the same
root transition as the active-L0 append.

### Semantic completion invariant

A semantic completion applies only to the exact still-live mutation identity
and semantic-input fingerprint. A superseding update or delete retires it.
Completion never re-encodes unchanged rows. Inference runs outside the append
lock, but publication reloads and compares the complete source COW record under
that lock, so slot reincarnation or another state transition causes a bounded
defer rather than stale publication.

### Bounded read amplification invariant

The number of extents visited for one term is bounded by policy. Exceeding the
hard limit makes compaction urgent and applies write backpressure before query
fanout can grow without bound.

## Physical Architecture

```text
ii42 index relation
  |
  +-- metapage
  |     active_manifest_ref
  |     active_l0_id
  |     active_l0_head/tail/frontier
  |     reusable_document_slot_cursor
  |     published_block_high_watermark
  |     storage_version
  |     statistics_epoch
  |     model_contract
  |
  +-- immutable manifest
  |     segment descriptors
  |     scorer/model contract root
  |     append-only lexical term-catalog root
  |     copy-on-write global term-directory root
  |     document identity/version table
  |     global BM25 scalar statistics
  |     reclamation horizon
  |     bounded authenticated retirement hints
  |
  +-- active L0 segment
  |     lexical postings
  |     semantic-pending identities
  |     completion/retirement records
  |
  +-- sealed immutable segments
  |     L0, L1, ... Ln geometric size classes
  |     lexical and semantic payload sections
  |
  +-- derived read surfaces
        persistent workload-folded neutral term prefixes
        optional statistics-specialized hot-term impacts
        explicit administrator full-fold image
```

All structures reside in one PostgreSQL index relation. "Lexical" and
"semantic" identify payload kinds, not independent indexes or lifecycles.

## Read-Shape State Machine

One logical posting stream may move through four physical read shapes. These
are performance states, not separate indexes or consistency modes:

```text
ACTIVE
  lexical record is committed and immediately visible to the exact route
  a stale bounded accelerator may omit it until debt-driven refresh
  semantic state may still be pending
    |
    v
SEALED
  immutable fragmented extents are published through the COW term directory
    |
    v
NEUTRAL_FOLDED
  selected hot posting prefixes are contiguous and exact across statistics
  epochs; newer events remain an exact tail
    |
    v
IMPACT_SPECIALIZED_AND_WARM
  eligible hot lexical prefixes use the current-epoch impact loop and selected
  pages are resident when resources permit
```

Every transition is monotonic in authority: the prior checked root remains
readable until the replacement root is complete and atomically published.
`ACTIVE`, `SEALED`, and `NEUTRAL_FOLDED` return the same mathematical result.
The specialized state is also exact, but is eligible only for its recorded
statistics epoch. Losing heat counters, cache residency, or an in-progress
fold can reduce performance only; it cannot reduce visibility or ranking
correctness.

Normal worker convergence targets the observed hot working set, not every term
in the corpus. Consequently a quiet index can recover the current contiguous
peak path for the queries that matter without requiring a complete-corpus
rewrite. A cold term may remain in a bounded extent chain indefinitely and
become a future fold candidate only after measured query cost justifies it.

## Segment Identity And Manifest

Each immutable segment descriptor contains at least:

- segment id and generation;
- PostgreSQL block range;
- minimum and maximum mutation sequence;
- document-version range or sparse identity map;
- posting and retirement counts;
- lexical/semantic completeness state;
- size class;
- checksum and format version;
- immutable payload owner manifest;
- statistics contribution;
- term-directory contribution;
- oldest snapshot or transaction dependency.

Immutable objects retain their original owner identity across copy-on-write
manifest publication. In particular, a descendant manifest may reference an
ancestor-owned scorer/model contract and every unchanged lexical-catalog page.
Each reference must preserve the exact object identity, byte range, size, and
checksum. Adding a lexical term writes only a bounded catalog path; a seal must
never rewrite unchanged vocabulary bytes merely to transfer ownership.

The immutable manifest lists the exact sealed segment set. The metapage is the
single read root: one snapshot binds that manifest reference to an optional
immutable pending L0 plus the writable active L0 and their exact
record/sequence frontiers. It also owns a monotonic segment-id allocator.
It also owns the monotonic reusable-slot cursor used by foreground allocation.
Foreground appends therefore update only the bounded active tail and metapage
frontier; they do not rewrite the manifest or materialize the linked-L0
frontiers.

A descendant manifest may reference an unchanged immutable payload owned by an
ancestor manifest. The segment descriptor binds the payload block range,
object id, owner manifest id, byte count, and checksum into the descendant
manifest checksum. Readers validate that exact object identity against every
payload page. A seal therefore writes only the new segment payload and changed
metadata; it never copies an unchanged payload merely to transfer ownership.

The COW append writer validates the old manifest and directory, proves that
the descendant descriptor prefix is unchanged, and changes only directory
leaves for terms present in the new payload. It writes only the new payload,
changed copy-on-write catalog/directory pages, and a descendant manifest.
Existing neutral fold entries are inherited. New events remain visible as
post-coverage tails; publication never invalidates an unrelated neutral fold.
If global lexical statistics change, only epoch-specialized impacts become
ineligible.

Publication writes all new pages first, validates them, WAL-logs the manifest
reference, L0 frontier, and published block high-water mark as one metapage
switch, then makes the new read root visible atomically.

The pending-to-immutable publication transition preserves the active frontier
byte-for-byte. It replaces only the manifest reference, clears only the fully
sealed pending frontier, advances the published page high-water mark, and
consumes exactly one manifest identity. Publication cannot silently discard
writes that arrived after rotation. Immutable-object pages and active-L0 pages
may interleave in the relation while the worker builds. Safety comes from exact
object identity and checksums plus a nondecreasing high-water mark, not from
blocking foreground append until every immutable object has been written.

No reader discovers segments by scanning relation pages. Sealed-segment
discovery is bounded by the manifest and global term directory; the metapage
names the pending and active linked-L0 chains visible to that reader.

The manifest owns a small immutable scorer/model contract containing BM25
parameters, tokenization identity, empty-token identity, and the optional
semantic model contract. Lexical terms live in a separate append-only
copy-on-write catalog. Adding a term must not rewrite all prior vocabulary
bytes. These objects are metadata needed to compile a query, not a second
posting index. The old serialized matrix is not retained beside canonical
segments.

The physical scorer/model contract is a fixed 96-byte object. It contains no
term offsets or term strings and may therefore be referenced unchanged by
every compatible descendant manifest. Vocabulary text is partitioned into
immutable catalog blobs, each owning one contiguous stable term-id range. Every
COW term record carries the complete checked catalog reference for its term.
An initial build binds all terms to one catalog; a seal with unseen terms
writes only one catalog for the appended suffix and binds only those new term
records to it. Numeric term-id indexes carry no catalog references.

Publication order is catalog blob, changed COW leaves and parent paths, then
manifest. The metapage root changes only after recursive closure validation.
A crash before that switch can leave unreachable objects but cannot expose a
term without its catalog. Bounded segment compaction copies term catalog
references unchanged because physical posting consolidation does not rename
terms or change the query contract.

### Canonical segment payload

Each segment stores a checksummed little-endian payload with:

- term-ordered runs carrying an explicit scoring kind;
- segment-local document ids;
- one four-byte value per posting, interpreted as neutral lexical TF or direct
  impact solely from the run kind;
- an optional strictly ordered local-to-global document-slot map;
- immutable tuple-version records and transaction-owned retirements.

Compaction may remove every event from a selected sequence interval after its
retired document state is authoritative in the COW directory. That interval is
represented by one empty `history barrier` descriptor and payload. The barrier
has no lexical, semantic, retirement, document, or slot content; it preserves
only immutable sequence coverage and remains inside the same manifest and page
lifecycle. It is not a tombstone index or a second metadata authority.

The logical global term directory is derived from these runs and is
independently checksummed. Physically it is a persistent paged copy-on-write
map. A leaf owns a bounded term-id range and stores each term's exact raw
physical document frequency, bounded extent chain, and optional term-local
fold references and coverage. Independent fold objects are reached through
those entries, not through one manifest-wide fold slot. Extents identify immutable payloads
by stable segment/object identity, never by a position that shifts when the
manifest segment array changes. Appending or compacting a payload rewrites only
the leaves and root path touched by that payload's terms. It does not inspect
older posting bytes or serialize every unchanged term.

The lexical term catalog follows the same rule: stable numeric term ids are
append-only, and new normalized UTF-8 terms append one bounded immutable range
rather than rewriting old strings. A cold attach groups identical catalog refs
from COW term records, reads each range once, validates exact contiguous
coverage and owner identity, then reconstructs the query dictionary. Model and
semantic atom ids occupy their fixed namespace and carry zero lexical catalog
refs. A warm shared lookup may cache catalog or directory pages, but the
checked relation pages remain the authority and the cold path remains exact.

Pending-seal payload construction follows the same changed-key boundary. The
worker resolves each changed atom to a stable term id, sorts only changed
postings by `(term_id, local_document_id)`, and serializes canonical runs
without constructing vocabulary-sized scoring metadata. Unknown normalized
terms are sorted and deduplicated only within the pending frontier, receive one
deterministic append-only id suffix, and are handed directly to the lexical
catalog writer. Existing catalog bytes and the stable scorer/model contract
are never cloned for this publication.

This removes persistent and transient `O(vocabulary)` work from mandatory
seal. Explicit `REINDEX` and test-oracle paths may still construct a
disposable complete vocabulary, but ordinary query and maintenance paths do
not. Query cache state is therefore neither publication authority nor a
prerequisite for bounded writes.

Text manifests therefore own one checksummed copy-on-write lexical lookup
accelerator. It maps normalized term bytes to stable term ids, is updated in
the same unreachable-object build and atomic manifest publication as catalog
and term-directory changes, and is included in the same recursive reachability
and reclamation closure. Immutable lexical catalogs remain the vocabulary
authority; the lookup is reconstructible during explicit build, REINDEX, or
migration and may never have an independent SQL object, worker, generation, or
rollback path. A pending seal reads only buckets/pages addressed by changed
terms and path-copies only affected lookup pages. Numeric-id indexes carry no
lookup root. Corrupt or mismatched lookup metadata fails closed rather than
falling back to an ordinary vocabulary scan.

The lookup representation is a packed 64-way hash trie. Internal nodes contain
only sorted occupied slots and complete immutable child references. A bucket
contains full normalized bytes, stable term ids, and their persisted hash;
hash-prefix collisions therefore remain exact byte comparisons. Buckets target
4 KiB and may span an immutable page chain for an exceptionally long term or
full-width hash collision. A split rewrites only the overflowing bucket and
its radix ancestry. The per-index hash seed and codec identity are immutable
lineage metadata, persisted with the lookup root and reused by every descendant
manifest. Catalog order and bytes remain the reconstruction oracle.

The core oracle passes exact existing/new term classification, collision-safe
byte equality, unchanged-root readability, contiguous stable-id validation,
changed-path allocation accounting, codec round trip, and checksum corruption
rejection under ASan/UBSan. Its physical contract now also stores complete
child page locators and separate canonical-object and page-envelope checksums.
Objects are prepared and bound bottom-up; externally loaded ancestors may be
path-copied without materializing the old tree. A fake immutable page store
proved cold-restart lookup, full recursive closure, a bounded external suffix
patch, simultaneous old/new-root readability, and fail-closed payload/ref
corruption after the original in-memory trees were freed.

Manifest v10 introduced the lookup root and immutable hash seed under an
explicit flag. The canonical codec, object-kind/owner checks, page-range
overlap checks, published-high-watermark closure, and manifest checksum all
cover the new root. An absent lookup requires both a zero seed and an absent
ref, while a present lookup requires a nonzero vocabulary and seed; malformed
metadata therefore cannot silently enable a fallback scan.

Native relation-page publication writes the lookup closure bottom-up, validates
it recursively, and switches the manifest root atomically. Fresh build, suffix
path-copy, no-new-term append, compaction, fold, restart, and REINDEX all retain
one lookup lineage. The pending-seal worker issues one bounded lookup per
unique changed term and fails closed on missing or mismatched lookup metadata.

Manifest v12 adds a second reconstructible accelerator for ordered prefix
expansion. Its leaves contain at most 128 exact normalized term bytes and
stable ids in byte order. Internal nodes contain at most 48 child references
and each child's exact maximum key. Prefix queries seek the first possible
leaf, emit only matching entries up to the caller's explicit expansion budget,
and stop as soon as the ordered key range leaves the prefix. A zero-match
lookup therefore reads at most tree depth rather than scanning the vocabulary.

New lexical terms are admitted only as one contiguous catalog-id suffix. The
ordered tree can consequently append by loading the right-edge path, merging
the bounded suffix, and path-copying changed leaves and ancestors. Parent
levels distribute children evenly and never leave a singleton node; the
47/48/49-child boundary must form legal balanced groups such as 24/25. Full
build, suffix patch, restart validation, recursive reachability, reclamation,
and physical replication all use the same checked object references. Missing
or corrupt prefix metadata fails closed and requires explicit reconstruction;
ordinary queries never fall back to an `O(vocabulary)` scan.

The original fixed-change benchmark isolated a second source of global work:
the retired-page experiment recursively inventoried every current term,
document, payload, catalog, fold, and lookup object before preparing a reuse
arena. Keeping that step in mandatory seal produced medians of `5.93 ms`,
`64.81 ms`, and `272.93 ms` at 2,000, 20,000, and 100,000 terms even after
bounded lexical lookup. Omitting it produced `1.29 ms`, `1.51 ms`, and
`1.93 ms`. Mandatory seal, compaction, and fold therefore prepare append-only
closures. They may allocate pages already proven safe by an earlier completed
FSM handoff, but never perform long writes while draining current readers.

The flat `term_offsets + extents` object remains only an internal differential
oracle. Retaining it as the publication authority would make
every seal allocate and serialize `O(vocabulary + extents)` metadata even
though posting payloads are copy-on-write. It may survive only as an optional
derived read image after the paged directory is authoritative.

A COW node stores the complete immutable page-chain locator, owner identity,
byte count, inner object checksum, and outer page-envelope checksum for every
child. A logical object id alone is insufficient after restart and would
require another corpus-scale locator table. New objects are therefore written
bottom-up: serialize a leaf, append and validate its actual page chain, bind
that locator, then serialize its parent. Foreground L0 appends may interleave
between these immutable objects because parent refs name exact page ranges;
directory correctness does not depend on a predicted contiguous allocation.
The root is published only after recursive closure validation succeeds.

Term-fold references obey the same rule as COW child and lexical-catalog
references. Each COW term record stores the complete immutable page-chain
reference for its fold object, not only a logical object id. Cold attach and
recursive reachability therefore remain exact without a second fold catalog
or object-id locator.

Physical publication writes every leaf and parent into real WAL-protected
PostgreSQL relation pages, then resolves one term through one bounded radix
path and its leaf. The same roots resolve after PostgreSQL restart. Manifest
v12 names both exact hash-COW and ordered prefix-COW roots explicitly and
validates all recursively retained ancestor-owned children before publication.

A canonical value array avoids duplicating TF and impact storage, while the
scorer selects its source once per extent so the inner posting loop remains
branch-free.

## Virtual-Contiguous Segmented CSC

The reader must not execute an isolated search per segment.

For each term, one global directory lookup returns an ordered, bounded read
plan with an optional stable major fold, an optional geometric minor fold, and
the remaining extents:

```text
term_id -> [
    major_fold(object, offset, count, coverage_sequence)?,
    minor_fold(
        object,
        offset,
        count,
        start_sequence,
        coverage_sequence
    )?,
    (
        stable_segment_id,
        posting_offset,
        posting_count,
        sequence_range,
        scoring_kind
    ),
    ...
]
```

The chain is ordered by stable document identity or another scorer-compatible
order. Each posting key owns an independent immutable fold object and coverage
sequence. This avoids coupling unrelated keys during rewrite, invalidation,
or reclamation. `scoring_kind` is explicit: lexical-neutral extents apply current
global BM25 statistics, semantic-impact extents add model weights directly,
and an epoch-valid lexical-impact fold may use the specialized hot loop. The
kind is part of the checksummed directory contract; it is not inferred from a
second index or query API.

Query execution:

1. resolves the term once;
2. obtains its extent chain;
3. scans every visible fold/extent directly into the same score workspace;
4. applies retirements/version validity;
5. performs one exact top-k.

Unfolded retirements are represented by a bounded, sorted document-slot set,
not a corpus-sized bitmap. For each queried lexical term, the scorer performs
a linear intersection between that set and the already scanned posting
extents to derive the live document frequency. Live document count and total
document length come from the same transaction-visible L0 replay. Retired
slots are excluded by their invalidated tuple-version identity. A fold
eventually consumes these retirements, so this extra intersection exists only
on the bounded dynamic path and disappears from the converged hot path.

Sealing does not make retirement visibility implicit. Retirements in immutable
payloads must already be frozen beyond PostgreSQL's safe non-removable
snapshot horizon. Attach collects only their compact records, globally sorts
and deduplicates the document slots, invalidates their tuple identities, and
checks the manifest's live count and length against the resulting version
directory. Active and pending L0 retirements are merged into that same bounded
set. No historical posting payload is rescanned to recover retirement state.

All kinds accumulate into the same score workspace. In particular, semantic
completion appends semantic-impact extents to the same term directory; it does
not create a semantic result list that must later be fused with lexical
results.

The quiescent hot-key case contains one major fold per selected term and uses
the existing contiguous scorer hot loop. A structurally converged cold key may
retain bounded minor/tail surfaces indefinitely.

## Stable Document Identity

Physical TIDs remain the returned PostgreSQL identity, but segment correctness
requires a stable logical document-version slot:

- insert allocates a new version identity;
- update publishes the replacement; VACUUM retires the old identity;
- delete is hidden by heap MVCC and VACUUM publishes retirement;
- HOT-chain resolution follows PostgreSQL visibility and the indexed-input
  fingerprint;
- CTID reuse cannot revive an old posting;
- reclamation occurs only after VACUUM and the safe snapshot horizon.

The canonical identity is one score slot per immutable heap tuple version
within a checked published root. A foreground update never immediately reuses
the old slot: it appends a replacement slot. PostgreSQL later identifies the
globally dead predecessor through VACUUM, when II-42 appends its exact
transaction-owned retirement; DELETE follows the same retirement path without
an `aminsert` callback. Records carry the physical TID, mutation sequence,
transaction identity, document length, semantic state, and indexed-input
fingerprint. Ordinary compaction may move those records but may not renumber
live slots.

Permanent global uniqueness is neither required nor acceptable for a
fixed-live-set product. A later descendant root may reuse a numeric score slot
only when all of these conditions hold:

- PostgreSQL's removal horizon makes the retired tuple version immutable;
- no active or pending L0 record references the prior incarnation;
- no immutable posting, fold, retirement, or semantic event in the descendant
  root references it;
- the COW document authority records zero current-root residency; and
- replacement allocation and the new document record publish in one checked
  root transition.

The slot identity is therefore `(root lineage, slot, owning sequence)`, not the
integer alone. An old reader retains the old root, COW record, postings, and
TID for the prior incarnation while a new reader may see the replacement at
the same numeric slot. A single current root must never expose two
incarnations of one slot.

Top-k tie order follows the owning `born_sequence`, not the reusable numeric
slot. A v3 read snapshot therefore derives one disposable generation-local
array of current valid slots ordered by `(born_sequence, slot)` from the
checked document COW authority and the visible L0 overlay. Aborted holes and
snapshot-invisible incarnations have no valid TID and do not enter the array;
its cardinality must equal the snapshot's visible document count. The array is
read-cache state, not persistent authority and not a second lifecycle.

Positive scores still come from the single global scorer. If fewer than `k`
positive scores exist, MVCC zero-score completion walks only the required
prefix of this live order, skipping candidates already selected. The all-zero
path for an empty or unknown query atom uses the same bounded prefix. It must
never scan `document_slot_count` merely to reproduce tie order. Any non-v3 root
fails closed at installed query, mutation, maintenance, preload, and status
boundaries. Explicit `REINDEX` is the only supported operation that publishes a
current v3 root. Generation-attachment cost and cache residency remain subject
to the full 40k/250k performance and RSS gates.

Foreground claims are serialized by the append lock and a root-persisted
monotonic cursor. A claim performs one current-manifest read and one bounded
document-COW lookup starting at the cursor. The owning UPSERT then advances the
cursor beyond its claimed slot in the same read-root publication. Rotation and
maintenance preserve that cursor while either active or pending L0 can contain
an unsealed claim. A descendant root resets it to zero only after both linked
frontiers are empty. Resetting does not scan slots: zero is only the origin for
the COW radix summaries' next bounded reusable lookup. This may temporarily
skip a lower slot that became reusable after the cursor passed it, but
convergence reopens that capacity without permitting two live claims or making
foreground work depend on delta size.

Slot reservation precedes transaction outcome, so an aborted insert or update
can leave an identity hole. Sealing persists that reservation as a strict
frozen aborted-hole record with no TID, document length, fingerprint, semantic
state, or posting. TID lookup, corpus statistics, candidate generation, and
scoring ignore it. Once the same zero-residency and removal-horizon conditions
hold, the hole becomes reusable capacity rather than permanent workspace.

The manifest therefore records both `visible_document_count`, used by global
BM25 statistics, and `document_slot_count`, used by the score workspace. The
latter is a high-water capacity, not a lifetime tuple-version count. It may
remain nondecreasing between full rebuilds, but safe reuse must bound it by
peak simultaneously resident versions rather than historical churn. Recent
retirements remain snapshot-aware; only retirements older than the safe
horizon may be folded away. Attach-time/shared read state may cache retirement
metadata, but a query must not allocate or scan a corpus-sized validity bitmap.

### Document/version COW authority

The manifest owns one persistent copy-on-write document/version directory
keyed by the root-relative document slot. It is metadata authority, not a second
posting index or a second mutation lifecycle. Foreground writes still append
exactly one transaction-owned mutation to linked L0; sealing applies the
committed metadata effects from that same immutable frontier to the directory
in the same manifest publication that adds the posting segment.

One leaf record contains:

- the immutable slot, owning sequence, transaction outcome, TID, length, and
  indexed-input fingerprint;
- the latest exact semantic transition sequence, state, failure count, error,
  and retry deadline;
- retirement identity required by VACUUM and snapshot-safe query attachment;
- exact lexical, semantic, and metadata-event residency counts used to prove
  that a retired incarnation has been completely evacuated.

An aborted reservation remains a strict hole record. A semantic completion or
quarantine updates only the existing slot record and never creates a second
document-version owner. A transition whose fingerprint does not match the
owner fails closed before a COW patch is built.

Radix children summarize only facts derivable from their leaves: live-version
count, unresolved semantic-pending count, the earliest actionable retry
deadline, and reusable capacity whose residency has reached zero. Those
checked aggregates let maintenance find one due semantic item or reusable slot
by one bounded root-to-leaf descent. It never scans historical posting payloads
or the complete corpus. A future-dated retry cannot block unrelated pending
rows because descent ignores children with no currently actionable record.

The document/version COW root is published and reclaimed under the same
manifest closure as payloads, the term directory, and folds. Linked-L0 overlay
remains authoritative for mutations newer than the manifest: query attachment
and semantic maintenance resolve the immutable leaf plus active and pending L0
records by sequence before acting. After a completion record is appended,
maintenance rotates and seals that bounded frontier before selecting the same
immutable pending owner again.

## Global BM25 Statistics

Lexical posting storage must be independent of mutable global statistics.

Segments store neutral posting facts:

- document identity;
- term frequency or a lossless term-frequency class;
- document length or a lossless field-length class;
- optional block metadata for skipping.

The manifest stores only corpus-wide scalar statistics:

- visible document count;
- total visible field length;
- statistics epoch.

Each term-directory leaf stores that term's raw physical document frequency
before retirement correction. Updating a row changes only leaves for terms in
the lexical mutation; the manifest never serializes an `O(vocabulary)` DF
array. Raw document frequency is bounded by the current root's score-slot
capacity, not by the current visible document count. After VACUUM retirement
closure, query attachment derives exact live document frequency by subtracting
the bounded immutable and L0 retirement intersection for each queried term.
The derived live value must not exceed `visible_document_count`. Before
closure, the raw statistics are conservative with respect to dead versions
even though heap MVCC already excludes those versions from returned rows. This
distinction lets ordinary sealing carry retirement statistics without
reopening or rewriting ancestor posting runs; selective compaction later
removes retired postings and lowers raw frequency.

After retirement closure, exact BM25 is:

```text
idf(t, epoch) * tf_norm(tf, doc_length, avg_length(epoch))
```

The scorer may use exact precomputed lookup tables for bounded TF/length
classes. This removes the need to rewrite every unchanged posting when global
statistics move.

Two read images are allowed:

1. **Neutral folded image**: stores neutral facts and remains valid across
   statistics epochs. It is the correctness and normal convergence surface.
2. **Impact-specialized image**: stores precomputed impacts for one exact
   statistics epoch. It preserves the current `score += impact` peak loop.
   Any corpus-statistics mutation makes it ineligible immediately, without
   affecting correctness. An idle worker may rebuild it from neutral index
   segments.

Semantic impacts are independent of lexical corpus statistics and may remain
direct or quantized posting weights.

## Write Lifecycle

### Foreground transaction

For automatic policies:

1. tokenize the changed indexed value;
2. append a transaction-owned lexical mutation to the active L0 segment;
3. record the exact document-version identity and retirement, if any;
4. for `sae = true, consistency = eventual`, append semantic-pending identity
   and input fingerprint without running the model;
5. WAL-log record bytes and owning metadata atomically;
6. let PostgreSQL commit decide visibility.

Aborted and prepared transactions remain governed by heap MVCC. Physical debt
from aborted records is reclaimable but never query-visible.

### Semantic completion

The shared runtime worker:

1. discovers pending work from a durable bounded frontier;
2. validates the current PostgreSQL-visible tuple chain and input fingerprint;
3. encodes a bounded batch;
4. revalidates the visible tuple chain and fingerprint after inference;
5. appends semantic completion or bounded quarantine state;
6. leaves publication to the normal L0 rotation and COW seal lifecycle;
7. schedules, but does not require, physical compaction.

Query inference remains the highest runtime priority. Semantic completion is
next. Compaction never consumes the model.

Document inference is never pulled into a foreground mutation or a query as a
fallback. Until a matching completion is published, a newly committed
document is deliberately lexical-only. Query encoding for an SAE query remains
the normal bounded online model operation; it does not infer missing document
postings.

Pending sealing does not wait for model inference. A lexical UPSERT may be
sealed with one immutable document-version owner marked `SEMANTIC_PENDING`.
A later completion or quarantine references that exact slot and input
fingerprint but does not create another document-version owner. While it is in
linked L0, the transition overlays the sealed or pending owner. When it seals,
the immutable payload stores the same transition as a state event alongside
any semantic-impact postings.

Manifest v7 and payload v3 persist a checked transition count and fixed-width
state records. A semantic-only payload uses a sparse global-slot map, so it
can carry completion impacts or quarantine state without copying the lexical
owner. Selective compaction unions those slot maps and keeps only the latest
transition for each immutable slot.

Readers resolve one effective semantic state per document version by checked
slot, fingerprint, PostgreSQL visibility, and monotonic sequence. A stale
completion whose fingerprint no longer matches its target cannot affect
search. An empty semantic output and a quarantined poison row remain
representable even though neither has posting values.

A valid HOT successor is not a stale semantic input. If PostgreSQL follows the
indexed root TID to a visible HOT-chain member and the indexed input fingerprint
is unchanged, the staged completion remains valid for that posting owner.
Conversely, an indexed update or delete that removes or changes the fingerprint
causes publication to append an empty terminal transition for the replaced
owner and discard the stale model output. This drains immutable semantic debt
without inventing a second owner or forcing unchanged HOT rows back through the
model.

Completion and quarantine appends remain ordinary transaction-owned L0
records. If PostgreSQL crashes after the record bytes are appended but before
the maintenance transaction commits, recovery keeps the prior semantic debt
authoritative and ignores the aborted transition. A later worker retry may
encode and publish the same immutable owner exactly once through normal MVCC
visibility; no separate completion journal or repair scan is required.

The final append is a compare-and-append operation against the complete source
COW record, not only its numeric slot or fingerprint. While holding the same
append lock that publishes the L0 root, the writer loads the current manifest
and follows one fixed-depth COW path to the slot. Owner sequence, TID,
fingerprint, semantic transition, retirement, and residency must all still
match. The lookup opens at most `II42_DOCUMENT_COW_RADIX_LEVELS + 1` immutable
objects and is independent of corpus cardinality.

Compaction preserves one version owner. If a selected range contains both the
owner and its final transition, it may materialize the final state into the
replacement owner and discard the redundant event. If the owner is outside
the selected range, the replacement must retain the latest exact transition.
This keeps semantic completion proportional to changed documents and avoids
rewriting an old, potentially large lexical segment merely to change one
document's semantic state.

Successful semantic completion is never re-inferred by sealing, compaction,
structural fold, workload fold, impact specialization, VACUUM, or page warming.
Those operations consume existing posting records and immutable index pages.
Only a new or changed document fingerprint enters `SEMANTIC_PENDING`; a
quarantined row may be retried according to its bounded retry policy. A full
`CREATE INDEX` or explicit `REINDEX` intentionally derives the complete corpus,
including semantic postings, because it publishes a new physical root and
model contract.

### Sealing

An active L0 rotates at the soft record or page frontier: 65,536 records or 512
pages by default. This capacity frontier is immediate. Smaller coalesced debt
may rotate after `ii42.maintenance_low_debt_interval_ms`, one hour by default,
so low-rate indexes still converge without creating a seal after every write.
This is a background scheduling age, not a serving-root expiry; the old root
and any compatible accelerator remain queryable throughout.
Rotation is one short, WAL-protected metapage switch: the old active frontier
becomes immutable pending and a fresh segment id becomes active. It performs
no payload rewrite, heap scan, tokenization, or model inference. Foreground
writes may continue into the fresh active L0 while queries read both frontiers
through the same global score workspace.

The worker seals pending L0 by building its local term dictionary and
immutable posting blocks without reading or rewriting older payloads. It
publishes a copy-on-write manifest that retains exact ancestor-owned payload
references, adds the new segment, and replaces only derived metadata. The next
global term directory reuses all untouched COW pages and updates only leaves
named by the new payload's runs. Newly observed text terms append through the
term catalog without copying prior vocabulary strings. Sealing therefore does
not need old posting bytes or corpus-wide metadata serialization. It must
finish before the new active L0 reaches its hard limit; otherwise bounded
backpressure is preferable to unbounded query fanout or foreground
compaction.

For an eventual SAE index, sealing freezes committed lexical UPSERTs as
semantic-pending versions even when their completion has not arrived.
Completion and quarantine records already present in the same pending
frontier seal as immutable semantic state transitions. Later transitions may
seal in semantic-only segments that reference existing global slots through a
sparse document map; they do not duplicate tuple-version metadata. Thus model
throughput can affect semantic freshness but cannot prevent structural L0
sealing or force foreground writers to wait for inference.

The implemented beta contract is deliberately one-way. A convergent
eventual-SAE foreground UPSERT persists its semantic input fingerprint, and
pending seal publishes the committed lexical version plus `SEMANTIC_PENDING`
state into the manifest-owned document COW tree. Realtime convergent-SAE writes
fail closed. Initial semantic v3 build, bounded worker completion, transition
sealing, crash recovery, VACUUM, restart, replication, and explicit `REINDEX`
are qualification gates for the one native format. Experimental intermediate
semantic payloads are not translated or accepted as runtime fallbacks.

Each L0 and immutable RETIRE record carries the retired version's exact
document length. The worker can therefore update live document count and total
length from the old manifest plus pending records alone, and later selective
compaction remains self-contained without reopening an ancestor document
version. Read replay checks the L0 length against current document-version
metadata before accepting the retirement. The L0 and segment payload formats
are deliberately rebuild-only and reject earlier length-less retirement
encodings rather than guessing statistics.

Sealing adds committed UPSERT term frequencies to raw physical document
frequencies in the affected term-directory leaves but does not subtract
committed retirements. Retirement subtraction remains a checked read-side
correction until compaction consumes the retired posting runs. Consequently,
raw frequency is validated against score-slot capacity, while corrected
live frequency is validated against the visible document count.

## Compaction And Fold

Compaction is index-to-index transformation. It never reads the source heap,
retokenizes unchanged text, or invokes the model.

A replacement segment descriptor must not cross an active term-fold coverage
watermark. The selector refines an unsafe range or advances the fold before it
publishes the replacement. For a current-format COW root produced before this
guard existed, the exact COW tail descriptor can recover a missing historical
boundary: a matching descriptor identifies a tail run, while an absent one
identifies a run already represented by the fold. This repair is enabled only
when the watermark is no longer a manifest segment boundary and the manifest
declares the COW term directory. Other straddles remain format errors.

II-42 has two distinct convergence loops:

1. **Structural convergence** is mandatory. It first keeps lexical L0
   rotation and sealing inside their hard availability bounds without waiting
   for model inference. Once the lexical frontier is safe, it completes or
   quarantines actionable semantic work before starting larger compaction or
   fold work. It then bounds term fanout, applies safe retirements, and
   reclaims storage. It may use bounded whole-segment compaction or a
   term-local structural fold when a large segment range cannot be rewritten
   within one maintenance budget. It protects correctness and worst-case
   latency.
2. **Workload convergence** is optional. It folds fragmented hot-term prefixes
   and may specialize their impacts for one statistics epoch. It recovers peak
   locality but is never needed to answer a query correctly.

The loops share one manifest and one worker scheduler, but not one urgency
class. Workload convergence may use only residual CPU, I/O, and model-runtime
headroom after structural work is within its service-level bounds. The normal
priority is:

1. rotate or seal a lexical frontier approaching hard write pressure;
2. complete actionable semantic versions and enforce their freshness SLA;
3. perform mandatory bounded compaction, retirement, and reclamation;
4. refine, specialize, or warm optional hot folds.

Inference and immutable I/O may overlap only when they use independently
budgeted resources. Root publication remains serialized through the same
manifest transition. Document inference is never moved into foreground
writes, cold-query repair, or query-time fold admission.

### Tiered segment compaction

Segments enter geometric size classes. The scheduler merges a bounded set of
similarly sized segments, applies retirements safe for the selected horizon,
and publishes replacement descriptors. Work is proportional to selected
segments, not corpus size.

Policy targets:

- soft target: at most four extents per hot term;
- structural target: at most eight extents per term;
- checked format ceiling: thirty-two extents per term;
- merge similarly sized segments;
- avoid merging the largest segment for small incoming writes;
- preserve enough free pages for foreground append;
- rate-limit background write amplification.

The soft and structural counts include every major, minor, and raw-tail read
surface for that posting key. A large initial build may temporarily exceed the
structural target because PostgreSQL requires each serialized payload object
to remain below its allocation limit. The 32-extent ceiling accommodates the
observed 27-segment PubMed initial build while remaining a checked format
bound, not a steady-state target. Such a generation is valid up to the checked
format ceiling and is then ordinary mandatory convergence work.
Structural convergence may leave one major, one minor, and a bounded tail; it
need not pay for a major rewrite merely to reach the optional one-surface hot
shape.

Whole-segment compaction is preferred when a small contiguous descriptor range
can remove pressure. It is not sufficient as the only escape hatch: extents
for one term may span large, unlike segments whose combined bytes exceed one
worker budget. In that case the worker performs a **term-local structural
fold** for the pressured posting key. It writes one exact stable prefix,
updates only that COW term entry, and leaves unrelated terms and source
segments untouched. This uses the same physical fold object and coverage
invariant as workload folding, but admission is mandatory and independent of
query heat.

### Seal-time local collation

Sealing one pending L0 writes that segment in term-major order. Posting blocks
for the same key are colocated within the sealed payload where practical, and
each block records enough checked metadata for bounded seek and pruning:

- first and last root-relative document slot;
- posting count and payload byte range;
- maximum direct semantic impact;
- conservative lexical upper-bound ingredients for the neutral BM25 path;
- exact impact upper bound when an epoch-specialized image exists.

This is the cheap FIII-style locality step: it reorganizes only the pending
batch that is already being sealed. It does not read an older payload or
attempt cross-corpus contiguity. The COW term entry then exposes one logical
read plan containing optional major/minor folds plus ordered tail extents and
their block bounds.

Block identity is global, not segment-local:

```text
block_id = root_relative_document_slot >> block_shift
```

`block_shift` belongs to the checked query/storage contract and changes only
through explicit rebuild or migration. Every object reachable from one root
therefore describes the same document-slot incarnation ranges. Mapped runs must
remain strictly increasing in that root-relative document-slot order.
This lets query planning add the bounds from major/minor folds, multiple tail
extents, and semantic transitions into one block upper bound without opening
one result heap per segment. A segment-local block ordinal would make those
bounds incomparable and is forbidden.

The first product format stores enough extrema to derive a safe contribution
for either sign of query weight without duplicating document-length metadata
for every term:

- lexical-neutral term blocks store minimum/maximum term frequency;
- the existing COW document/version directory carries conservative
  minimum/maximum document-length summaries on every subtree reference;
- direct semantic and lexical-impact blocks store minimum/maximum impact;
- every block stores its posting range and first/last root-relative document
  slot.

The query derives one global document-block range from those persisted subtree
summaries. This is a logical document-block directory, not a second physical
tree or lifecycle: an INSERT, UPDATE, retirement, or semantic transition
path-copies the same document/version COW path already required by the
authoritative record. Length extrema may conservatively include retired or
superseded versions until a bounded refinement removes them; this can loosen
pruning but cannot hide a candidate. Active and pending L0 records contribute
checked transient extrema to the same global block before pruning. Missing,
stale, or corrupt bound metadata fails closed to exact scanning, never to an
underestimated bound.

One query orders the global document blocks by the sum of every relevant
fold, immutable-tail, active-L0, and pending-L0 contribution bound. It then
maintains one result heap and skips a block only when its conservative bound
is strictly below the current heap threshold. Equality is scored so the
existing score-then-document-id tie order remains exact. Missing optional
block metadata selects the existing exact mixed scorer; malformed checked
metadata remains a storage error rather than being silently ignored.

The block size is a measured format parameter, not copied from the old
read-only SAE prototype. One-document blocks produced tight bounds there but
also made block-entry visitation scale nearly linearly with corpus size.
Qualification must choose the coarsest block size that preserves useful
pruning without increasing the static performance matrix.

For neutral lexical blocks, query-time pruning may use a conservative bound
derived from persisted term-frequency/document-length extrema and the current
global statistics. A loose bound may reduce pruning efficiency but may never
drop a candidate. An epoch-specialized hot fold may persist tighter exact
bounds. Semantic-impact blocks persist their direct maximum.

### Term-local structural and workload fold

The worker tracks bounded, decayed heavy hitters over lexical terms and
semantic atoms. It does not persist query strings or result lists. Query
traffic selects posting keys, because posting-key folds remain reusable across
different queries and preserve the single additive scorer.

Hard-pressured or frequently queried fragmented posting keys receive at most
three exact physical regions:

```text
major_fold(term, <= c0)
minor_fold(term, (c0, c1])
raw_tail(term, > c1)
```

The major fold is a stable large prefix. The minor fold is a geometrically
grown compiled interval after the major. The raw tail is a bounded chain of
later durable extents. A query reads all present regions through one global
block schedule and one score workspace. Their sequence intervals are disjoint,
so the result is identical to reducing the authoritative fragment history.

The worker builds a first minor from a bounded set of complete tail extents. It
replaces an existing minor with `minor + tail` only when the new eligible tail
is at least comparable to the current minor, or when a mandatory hard-fanout
repair requires a bounded action. This geometric carry prevents repeated
rewriting of the large major prefix for small updates. It promotes
`major + minor` into a new major only when one of these conditions holds:

- the minor reaches a measured fraction of the major;
- a quiet interval plus expected hot-query savings repays the complete rewrite;
- a mandatory surface bound cannot otherwise be restored.

The initial native policy compares uncompressed selected posting bytes with
the checked prior minor object bytes and promotes when the checked minor object
reaches one half of the major. These ratios are scheduler policy, not format
constants. Hard fanout remains an exceptional correctness-preserving escape
and is reported separately from optional workload admission. Publication
always validates the root and both coverage boundaries, writes the replacement
object outside the current root, reads and checks it back before the root
switch, and leaves the prior major/minor/tail plan authoritative after any
failure.

For each selected term, a fold action reduces only the complete globally safe
immutable interval chosen for that term. It writes one independent immutable
fold object and does not scan or rewrite unselected terms. The fold is a
reconstructible persistent projection inside the same relation and manifest,
not a second authority. Co-access may influence scheduling and volatile page
warming, but never couples multiple keys into one durable object. A later
update can therefore advance or invalidate one key without rebuilding any
other key, and no query string, candidate set, rank list, or top-k result
becomes persistent index state.

There are two admission modes:

- structural admission is triggered by a hard extent/fanout or retirement
  bound that bounded whole-segment compaction cannot safely resolve;
- workload admission is benefit-driven, not just frequency-driven:

```text
expected_fold_benefit(term)
    = expected_queries_before_obsolete
    * max(0, measured_fragment_cost - estimated_folded_cost)

fold_priority(term)
    = expected_fold_benefit
    * max(1, measured_pruning_slack)
    * stability_probability
    / (
        bytes_to_rewrite
        + estimated_cache_displacement_bytes
      )
```

The exact formula is implementation policy, not stored correctness state. It
must include observed extent transitions, bytes scanned, retirement checks,
statistics churn, block-bound tightness, and candidate work that loose bounds
failed to prune. It is bounded by per-index and database-wide byte budgets.
Frequency alone is insufficient: a frequent one-extent term has no fold
benefit, while a moderately frequent fragmented term with loose bounds may be
expensive. Admission and eviction use hysteresis so a small heat fluctuation
cannot repeatedly promote and discard the same surface.

A worker folds a stable immutable prefix while foreground writes continue in
the active L0. Publication updates only the affected term-directory leaves.
If writes arrive, the major and minor remain valid and new records form a
bounded tail. If the same term remains hot, later maintenance first advances
the minor; it does not copy the major until promotion is justified. No action
rebuilds unrelated terms.

For optional workload work, the implementation records both selected posting
bytes and checked fold-object bytes. A carry cannot occur while:

```text
selected_new_posting_bytes < current_minor_object_bytes
```

and a ratio promotion cannot occur while:

```text
2 * current_minor_object_bytes < current_major_object_bytes
```

Consequently low-rate writes accumulate in bounded immutable tail extents
instead of repeatedly copying either compiled level. Every optional rewrite
requires geometrically comparable new work. Structural pressure may override
the optional rule only to restore the hard read-surface bound, and telemetry
must distinguish that escape from workload convergence.

Source extents remain immutable and may still serve unrelated terms. The new
COW term record selects the fold first and the post-coverage tail second;
covered extents are omitted from that term's read plan but are not reclaimed
merely because a fold exists. Recursive manifest reachability keeps the fold
object alive, while ordinary segment compaction and snapshot horizons remain
the only authority for reclaiming source pages.

Retirements or semantic completions after coverage are ordinary tail events.
They do not make the prefix mathematically stale. A later fold may consume
them to reduce query overhead. This is what permits temporary bounded
degradation during writes and exact recovery after worker convergence.

The following validity rules prevent ordinary updates from causing global
fold churn:

| Change | Neutral major/minor folds | Impact specialization | Action |
| --- | --- | --- | --- |
| lexical UPSERT after coverage | valid | ineligible if corpus statistics change | scan the new tail |
| RETIRE after coverage | valid | ineligible if corpus statistics change | apply the retirement tail |
| semantic completion or quarantine after coverage | valid | unaffected for lexical terms | scan the semantic state tail |
| segment compaction below the same logical coverage | valid | valid only if epoch and coverage still match | retain the standalone fold reference |
| scorer, tokenizer, vocabulary, or model-contract change | invalid | invalid | rebuild or reindex under the new contract |
| cache eviction or restart | valid | valid if its epoch still matches | cold-read exact fold pages and warm lazily |

Fold publication never edits the source segment descriptor set merely because
one term was folded. The COW term entry selects the standalone major/minor
intervals and excludes exactly the covered source events for that term; other
terms may continue to use those source segments. Segment reclamation remains
governed by structural compaction and snapshot reachability, not by hot-fold
publication.

Fold objects and term-local coverage persist across restart and physical
replication. Volatile heat counters may be lost; correctness and previously
materialized locality may not. Existing fold descriptors also provide a
bounded preload list for the shared cache after restart.

### Persistent fold and volatile warming

A persistent fold and a cache entry are intentionally different:

- the fold is a checksummed immutable reduction of one posting key's exact
  event prefix and is referenced by the COW term catalog;
- warming is a best-effort request to retain the fold's hottest blocks in the
  shared arena or PostgreSQL buffer cache;
- eviction of warmed pages changes latency only;
- loss or corruption of a fold object prevents publication or falls back to
  the prior checked root; it never falls back to an approximate result;
- query strings and result lists are never persisted as fold state.

Because workload folding is optional, the worker may build and warm a new
minor or replacement major while foreground writes continue. The old
major/minor plus its visible tail remains exact until one short root
publication switches both coverage boundaries. The worker may prefetch the
replacement's selected blocks before that switch; failed or evicted warming
never delays publication correctness. After a quiet interval, repeatedly used
posting keys can promote `major + minor + tail` into one contiguous major and
reach the same scorer shape as a static index without requiring a
complete-corpus fold. During sustained writes they use the same mathematical
input through a bounded major/minor/tail path and may pay only the documented
read-amplification penalty.

For the narrow single-positive-term shape, the worker may additionally compile
the current persistent lexical-impact fold into one bounded score-sorted shared
projection. This is volatile layer-3 state, keyed by the complete read-root
identity and statistics epoch. It is built only by maintenance, never by a
query. The fast path is admitted only when there is no active or pending L0,
the requested term is resident, enough entries are available for `k`, and
every returned TID is visible to the query snapshot. Any failed condition
falls back to the exact page-native impact scorer.

Cache clear, capacity eviction, and restart therefore do not invalidate the
persistent layer-2 impact fold. Observation of a missing exact-root projection
creates bounded republish debt for the worker. Successful publication clears
that debt; root replacement invalidates it. An optional hot projection may
yield arena capacity to another required generation for the same index because
the durable fold remains an exact fallback. This keeps peak performance
recoverable without making query correctness, availability, or backend memory
depend on volatile residency.

Static-peak recovery is qualified on a frozen observed hot set, not inferred
from fold count. After semantic debt and mandatory structural debt reach zero,
the worker advances and warms that set until its score/rank checksum remains
identical and its warm QPS, median, p95, and p99 do not regress beyond the
release budget relative to the current static index. Cold unseen keys retain
the bounded first-hit fragment cost; guaranteeing their static cost would be
equivalent to a forbidden complete-corpus fold.

### Three read-shape layers

The implementation keeps three layers with deliberately different durability:

1. **Authoritative fragments.** Active L0, sealed segments, retirements, and
   semantic state transitions are the exact immutable/event history required
   for correctness.
2. **Persistent compiled views.** Neutral term folds, optional
   epoch-specialized impacts, and their block bounds are checked projections
   referenced by the same COW term directory. They survive restart and may
   replace fragment traversal only for their exact coverage.
3. **Volatile residency.** Shared-arena and PostgreSQL-buffer warming retains
   selected compiled pages. It is bounded, disposable, and never changes the
   selected logical postings.

A "fold" always means layer 2. A cache hit always means layer 3. Calling a
durable fragment a delta, or calling a volatile warmed page a fold, would
recreate ambiguous lifecycle authority and is forbidden.

### Derived semantic query accelerator

Large semantic posting lists may also use one disposable, root-derived query
accelerator. It is outside the three exact read-shape layers above: the packed
unified posting stream remains the sole score authority and exact fallback.
The accelerator has no SQL object, mutation path, encoder run, generation, or
worker of its own. The normal maintenance worker derives it only after lexical
and semantic convergence, records the exact source-root checksum in the same
manifest, and publishes the directory, term geometry, and forward rows in one
atomic root transition.

Current policy 7 uses directory v10, signed-int8 forward/transpose format v6,
and same-root scope v6 metadata when scope columns are declared. It retains at
most 64 seed documents per selected term and uses a `0.7` cluster heap factor,
`64x` candidate headroom, bounded residual candidates, and cross-term residual
accumulation. Every retained candidate is scored from its complete unified
forward row. Publication reads one source term at a time and spills its
document transpose to PostgreSQL temporary files, so builder RSS is not
proportional to total corpus postings.
The accepted bounded route is therefore the default when its policy and root
identity are current; a caller may explicitly request the packed exact route.

Any active or pending L0, root mutation, stale policy, corrupt child, missing
forward closure, unsupported query shape, negative query weight, or memory
admission failure selects exact packed scoring. Root successors clear the
accelerator reference, while retirement and deep reachability include its
directory and every term and forward child. The worker may later rebuild it
from already encoded postings; unchanged documents are never inferred again.
Reclamation is due when either the normal range-count threshold or 64 MiB of
retired blocks accumulates, and one action returns at most 64 MiB. One
contiguous multi-gigabyte accelerator therefore converges incrementally without
holding the reader fence for its complete size. The identity successor carries
the current accelerator when its authority checksum is unchanged, so reclaim
does not create an accelerator publication loop or an exact-route interval.

Exact cross-term residual accumulation requires one float per document and is
bounded by the 64 MiB query working set, or about 16.8 million document slots.
Larger roots with residual terms currently fail closed to packed exact scoring.
Summary, graph, sketch, DF-pruning, and semantic-error-budget variants remain
diagnostic until their broader row-level quality and native cost gates pass;
they are not implicit parts of the product route.

### Major/minor fold and exact-tail operating model

The normal steady state is not "base plus temporary delta" and does not require
an eventual complete-corpus fold. For each posting key, the COW directory
selects one exact logical stream:

```text
read_plan(key, snapshot)
    = inherited_major_fold(key, <= major_coverage)
    + optional_minor_fold(
        key,
        (major_coverage, minor_coverage]
      )
    + ordered_visible_extents(key, after=minor_coverage)
    - visible_retirements(key, snapshot)
```

The first two components are persistent, checksummed, term- or atom-local
compiled intervals. The final positive component contains active L0,
immutable pending L0, later sealed segments, and later semantic transitions.
All are first-class parts of the same index. The word `tail` describes its
position after the minor watermark; it does not make it temporary,
approximate, or a second lifecycle.

This model gives the two required operating points:

- during writes, lexical mutations are immediately searchable through the
  exact tail, while conservative block bounds and the hard extent limit bound
  temporary read amplification;
- after a quiet interval, the worker advances folds for posting keys whose
  measured query cost repays the rewrite, optionally specializes current-epoch
  lexical impacts, promotes each selected hot key to one major fold, and warms
  selected immutable blocks. Repeated hot queries then use the same contiguous
  scorer shape as a static index.

Heat identifies reusable posting keys, never query-result rows. It may be
derived from complete queries, but the durable projection is still a
term/atom fold shared by every query that uses that key. This prevents
correctness, MVCC visibility, or ranking from depending on query-log retention
or cache residency.

The heat model may additionally count adjacent-key transitions and repeated
co-access to prioritize nearby page warming. Durable admission and fold
publication still occur independently per key from measured fragment cost and
rewrite benefit. A large or unstable query cannot force every key it mentions
into one rewrite.

Global BM25 dependencies are not allowed to become eventual. Visible document
count, total field length, live document frequency, and retirement correction
remain exact for the pinned root. Only their read-optimized projection and
cache residency may lag. Otherwise an "eventual fold" could change scores
rather than merely change latency.

Semantic document inference is likewise excluded from the foreground and query
fallback paths. A lexical mutation is visible first and records one exact
semantic-pending fingerprint. Worker completion appends semantic impacts as
later events for that same document version. Those events enter the exact tail
and may be folded later; they do not invalidate an inherited lexical or
semantic prefix and do not require re-encoding unchanged documents.

### Working-set convergence

Normal convergence ends when:

- active and pending L0 remain below their latency budgets;
- semantic pending work is drained;
- tier and extent limits are satisfied;
- every term or semantic atom in the observed hot working set has one eligible
  major fold advanced through the current globally safe sequence, with no
  residual minor or immutable tail at the qualification watermark;
- current-statistics specialization exists for the hottest lexical terms when
  the corpus statistics have remained stable long enough.

Cold terms may remain in bounded immutable extents indefinitely. Their first
query uses the exact virtual-contiguous path and records heat; it does not
trigger synchronous fold. This is the deliberate difference between
working-set convergence and a whole-corpus rebuild.

A complete neutral fold is not a normal worker objective. It is allowed only
as an explicit administrator operation, `REINDEX`, migration, or qualification
oracle. It reads index segments rather than heap text and never re-encodes
documents, but ordinary maintenance must not depend on it.

### Convergence telemetry

The scheduler must measure the separate debts that the state machine exposes.
At minimum it records:

- active and pending L0 bytes, records, age, and distance to hard pressure;
- semantic pending count, oldest actionable age, retry deadline, completion
  throughput, and quarantine count;
- per-key extent count, physical page/object transitions, bytes scanned,
  retirement checks, block-bound slack, and avoidable candidate work;
- neutral-fold coverage lag and rewrite bytes for the observed hot working set;
- impact-specialization epoch lag and warm/cold page residency;
- foreground write p95/p99 and query median/p95/p99 while each maintenance
  class is active.

These values select work and prove service-level bounds. They are not another
index authority. Heat and cache residency may disappear on restart; manifests,
fold coverage, semantic state, and exact L0 frontiers may not.

### Impact specialization

After a neutral term interval is folded, an idle worker may derive exact
current-statistics impacts for that hot term. This object is a disposable
compiled read image, not posting or statistics authority. It covers the
complete effective neutral prefix, meaning the stable major plus the current
minor when present. Semantic-impact runs remain in those neutral fold objects and
are accumulated independently; the specialized object replaces only the
covered lexical-neutral runs with lexical-impact values.

The specialization is atomically publishable only if all of the following
remain unchanged from the worker's captured read root:

- manifest/root identity;
- statistics epoch;
- major and minor fold references and their effective coverage;
- the absence of unsealed lexical L0 mutations.

The query may select a specialization only when its epoch equals the attached
manifest epoch, its coverage equals the complete effective neutral coverage,
and the attached active and pending L0 contain no lexical mutation. A
semantic-completion-only L0 does not alter BM25 statistics and may remain a
separate exact semantic-impact tail, but an implementation that cannot prove
that distinction must conservatively reject specialization for any non-empty
L0.

A concurrent lexical write therefore makes the specialized view ineligible
immediately, before sealing advances the manifest epoch. The neutral folds and
dynamic exact path remain valid, so foreground write and query correctness
never wait for re-specialization. Sealing advances the statistics epoch and
keeps the old specialized object unreachable from the eligible read surface.
The worker later re-specializes only hot affected terms rather than rewriting
all lexical postings. A stale or partial specialization is a cache miss, never
an error and never a reason to reject a valid neutral read view.

## Worker Scheduling

One database-local scheduler owns the existing maintenance lifecycle.
Priorities are:

1. online query inference capacity;
2. hard structural safety: pending-L0 frontier, free-page reserve, hard extent
   pressure including mandatory term-local fold, and overdue visibility
   reconciliation;
3. semantic completion and poison-row isolation;
4. normal L0 sealing and soft extent-limit compaction;
5. workload term fold;
6. cold tier merge;
7. hot-term impact specialization;
8. optional space cleanup.

Semantic completion normally precedes large physical maintenance, but it may
not prevent lexical sealing from making mandatory progress. If the active L0
approaches its hard frontier, bounded sealing preempts completion so model
throughput cannot turn into foreground write unavailability.

The scheduler is the single policy authority, but CPU/I/O maintenance and
model execution need not be artificially serialized when their independently
metered resource budgets have headroom. Semantic batches may use the shared
model lane while an already admitted immutable compaction or fold uses the I/O
lane. Manifest publication remains serialized and every task revalidates its
ancestor root before the short COW switch. This permits useful overlap without
creating two index lifecycles or allowing optional work to steal query
inference capacity.

Fairness is age-aware with a bound on consecutive work for one index. A hot
large index cannot starve smaller indexes. Correctness never depends on
retaining scheduler hints across restart.

Every class has explicit per-round byte, CPU, I/O, and wall-time budgets.
Large reads and writes are chunked at immutable object boundaries so optional
work can yield between chunks. Query inference may preempt semantic
completion; semantic completion may preempt seal-independent compaction;
pending seal and hard fanout pressure may preempt all optional fold work. A
fold is admitted only when:

- no semantic backlog is above its latency budget;
- no pending L0 is approaching its hard frontier;
- no term is at its hard extent limit;
- no visibility reconciliation is overdue;
- estimated fold benefit exceeds rewrite and cache-pollution cost;
- database-wide background I/O and memory budgets have headroom.

This is deliberately stricter than a generic segment merge scheduler. It
follows the SILK principle that low tail latency requires explicit
foreground/background admission and preemption, not only a good merge
candidate policy. It prevents a quiescent-performance optimization from
creating foreground tail latency or delaying semantic freshness.

## Query Lifecycle

At query start:

1. pin the relation and one active manifest;
2. validate the index/model contract;
3. encode the query for `sae = true`;
4. select the best exact read surface:
   - matching impact-specialized term prefix plus visible tail;
   - otherwise neutral folded term prefix plus visible tail;
   - otherwise virtual-contiguous segment extents;
5. resolve terms once through the global directory;
6. accumulate all lexical and semantic evidence into one score workspace;
7. perform one exact top-k;
8. validate returned TIDs against the PostgreSQL snapshot.

There is no segment-local top-k and no fusion of independent result lists.

## MVCC, WAL, Recovery, And Replication

Every mutation, segment seal, compaction, and fold follows PostgreSQL relation
semantics:

- Generic WAL or equivalent WAL coverage ties page bytes to owning metadata;
- crash before manifest publication leaves the old manifest authoritative;
- crash during publication replays to exactly one authoritative manifest;
- crash after publication may leave reclaimable old pages, never an ambiguous
  read surface;
- old segments remain until no active snapshot can need them;
- prepared transactions are invisible until `COMMIT PREPARED`;
- savepoint rollback removes only its uncommitted logical contribution;
- physical standby replays the same manifest and segment set;
- read-only standby workers derive volatile caches but never publish relation
  state.

The per-index maintenance publication lock is transaction-scoped. A worker
keeps that ownership until transaction end so another maintenance transaction
cannot build from a root that is only buffer-visible. Active-to-pending
rotation and immutable COW publication also flush the final root WAL record
before reporting successful maintenance. This flush applies to physical
maintenance commit points, not to ordinary foreground L0 appends; foreground
transactions retain normal PostgreSQL commit and group-commit behavior.

The final root WAL record orders every immutable object written before it.
Therefore an immediate crash after a successful maintenance call recovers the
same manifest and linked-L0 frontiers observed by that caller. A failure before
that root becomes durable leaves the prior root authoritative and any staged
objects unreachable.

Cleanup is idempotent. Relation extension without manifest reachability is
recoverable garbage, not visible data. Recovery may truncate a provably
unreachable trailing range. Active-L0 and COW object appends may interleave,
so interior orphan pages are not assumed to form a truncatable suffix. They
are accounted exactly and may be consumed by later COW maintenance only after
a completed handoff has WAL-marked them recyclable and exposed them through
the FSM.

The current-root inventory is derived rather than persisted as a second
locator. It starts at the checked metapage root and visits the manifest,
query contract, immutable payloads, recursive term and document COW objects,
embedded lexical-catalog and fold references, and every linked active or
pending L0 page. Exact duplicate immutable references are deduplicated;
partial physical overlap fails closed. Status exposes physical, reachable,
interior-unreachable, and trailing-unpublished block counts only through the
explicit deep generation audit. Routine `ii42_index_status(...)` reads bounded
root metadata and marks deep-only fields null with
`diagnostics_complete=false`; monitoring therefore remains independent of the
50 GB or larger relation size.

Trailing cleanup uses a nonblocking relation `AccessExclusiveLock` as an
old-reader fence. After obtaining it, the worker re-reads the metapage and
root, then truncates only blocks at or above that root's published high-water
mark. A foreground reader therefore makes cleanup yield rather than wait.

Interior reuse remains separate from tail truncation and from mandatory L0
sealing. Ordinary COW work may claim pages that a previous, completed handoff
has already WAL-marked recyclable; it does not need to drain current readers
for those pages. When a new transition cannot carry its complete retirement
inventory inline, it uses this publication protocol:

1. under the per-index maintenance publication lock, load the bounded retired
   ranges authenticated by the build manifest;
2. prepare the complete retirement handoff in memory and write the full new
   immutable closure append-only, tracking every staged page range;
3. conditionally acquire relation `AccessExclusiveLock` and re-read the
   current manifest root and relation size;
4. publish the prepared root through the normal latest-root
   compare-and-switch without rerunning any COW write;
5. release the relation fence immediately after the root exchange;
6. WAL-mark the complete retirement handoff and expose it through the FSM
   under the extension lock, outside the relation fence;
7. if the fence is busy or the root changed, leave the old root intact and
   WAL-mark only the precisely tracked, never-published staging pages for FSM
   reuse.

For reclamation-only publication there are no replacement payloads or COW
patches. The in-memory allocator is consumed only as an ownership handoff, the
identity descendant manifest is written outside those ranges, and its sole new
retirement is the superseded manifest object. The identity closure is prepared
before the reader fence; only its checked root exchange occurs under the fence,
and marker writes and FSM exposure occur after release. The operation is
proportional to bounded retirement metadata and the manifest descriptor array,
never corpus or vocabulary size.

The fence drains readers that could still reference an ancestor root. Readers
starting after the fence see the unchanged current root, which cannot reference
the retired ranges. Foreground L0 writers continue to append beyond the
published high-water mark, so they cannot collide with reused ranges. The
maintenance publication lock prevents another immutable publisher from
allocating the same pages. If the fence is busy, maintenance writes append-only
without waiting. If the COW build or transaction fails, its overwritten pages
remain unreachable and are not trusted as free space. They are visible in the
physical reachability diagnostics; explicit `REINDEX` replaces the relation
when abnormal repeated publication failures make that debt operationally
significant. The checked manifest continues to be the only publication
authority. Thus reclamation is an optimization over one lifecycle, not a
second persistent allocator or a correctness dependency.

## Memory Ownership

The index relation and PostgreSQL shared buffers own durable corpus data.
Shared memory contains only:

- manifest and directory warm metadata;
- bounded model runtime state, currently governed by runtime ABI version 26;
- bounded query workspaces;
- optional immutable hot-term cache metadata;
- optional pointer-free exact-root resident folds for selected converged BM25
  or SAE indexes.

No backend owns a corpus-sized private copy. No segment fanout path
materializes all base documents. Memory admission has hard per-index and global
budgets with measurable eviction.

A converged index selected by `auto_preload > 0`, or explicitly preloaded, may
publish one exact-root fold when its complete measured image fits the global
shared arena. BM25 and SAE use the same pointer-free format and scorer; no
backend owns a corpus-sized private copy. Mutation invalidates attachment by
root identity, page-native scoring remains exact during drift, and the existing
preload worker republishes after convergence. Large or unmarked indexes stay
page-native. A bounded backend-local pure-BM25 snapshot remains only as a
subordinate fallback when postmaster shared runtime is entirely unavailable.
If shared runtime exists, BM25 and SAE both use resident-fold or page-native
execution. Relation pages remain posting authority in every mode.

Resident-fold publication copies the validated logical regions directly and
performs structural validation over headers and directories. It deliberately
does not zero or checksum the complete disposable allocation; durable relation
objects retain their own checksummed closure, and the fold is always discarded
when its root identity is no longer current.

The sole backend-local semantic exception is a bounded transaction-scoped
read-your-writes view. It is released at transaction cleanup and cannot become
a general index cache.

## Migration

This is the sole native storage version. Experimental intermediate formats are
not translated.

- the only historical product migration rebuilds `psql_bm25s` source data as
  a current II42 index beside the old index;
- normal current-index `REINDEX` uses the same current writer and is not a
  beta-format migration mechanism;
- unsupported II42 beta catalogs and roots are removed and recreated from
  source rather than upgraded in place;
- operational and status surfaces reject old physical formats; and
- upgrade-only functions, SQL scripts, and cross-format compatibility readers
  are not retained. The same-format COW fold-boundary proof described above
  repairs one current-writer invariant and does not translate a retired root.

## Performance Contract

All gates use the same host, dataset, binary build, warmup, query set, and
repeat count as the current baseline.

### Exactness

- fragmented, compacted, workload-folded, and impact-specialized
  surfaces return the same result as a full-rebuild oracle;
- static folded BM25 ranking is bitwise identical where the scoring order is
  unchanged, otherwise numerically and rank identical under the documented
  floating-point contract;
- SAE output preserves the same unified posting scorer semantics;
- INSERT, UPDATE, DELETE, HOT update, VACUUM, savepoint, 2PC, crash, restart,
  REINDEX, and replication all pass.

### Foreground writes

- foreground latency is independent of total corpus size;
- eventual SAE writes perform zero model inference;
- no foreground operation performs segment compaction or full fold.
- ordinary seal writes only changed posting payloads and bounded
  catalog/directory COW pages; it does not serialize the complete vocabulary
  or complete extent directory;
- ordinary seal does not inventory global page reachability or reclaim
  interior pages. Reclamation is deferred to compaction/fold, thresholded
  clean-state metadata maintenance. Unexplained debt left by abnormal failed
  publications is operator-visible and can be removed by explicit `REINDEX`.

### Dynamic query surface

The exact scorer selects among three bounded page-native read shapes. A wider
query against a fully converged immutable root may materialize only that
query's term postings, then batch the touched document pages through the same
accumulator and top-k implementation. Otherwise the scorer builds a compact
query-local block schedule, orders safe aggregate bounds from strongest to
weakest, refines document-length bounds lazily, and stops once every remaining
block is strictly below the global top-k threshold. If that metadata would
exceed 32 MiB, allocation is unavailable, or the query shape is otherwise not
admitted, the scorer falls back to exact document-ordered streaming block-max.
The streaming path keeps memory proportional to query runs plus `k` and is the
reliability fallback, not the expected broad-query peak path.

Query-local materialization is admitted only when the query has more than
eight terms, active and pending L0 are empty, every document slot is visible,
and a conservative allocation estimate is at most 8 MiB. Mutable overlays,
retirements, or a larger working set use the streaming exact path. Persistent
raw document frequencies are used only under the same all-slots-visible
condition; otherwise the scorer derives exact live frequencies through the
MVCC projection. All three paths therefore have identical ranking semantics,
one accumulator, and bounded backend memory. Fragmented runs are merged at the
metadata level into the same global block schedule rather than searched as
independent indexes. Worker compaction and term-local folds progressively
reduce run transitions and restore the fully converged peak shape without
requiring a corpus rebuild.

Initial acceptance limits:

- one or two extents per term: p95 latency at most `1.05x` fully folded;
- up to four extents per term: p95 at most `1.10x`;
- hard limit of eight extents: p95 at most `1.15x`;
- no result or ranking difference at any fragmentation level.

These are release limits, not permission to regress every workload to the
limit. The archived development record preserves the qualifying matrix;
future limits change only with deliberately refreshed evidence.

### Fully converged surface

After pending work, compaction, working-set fold, and specialization drain:

- every warmed core benchmark row must remain within the baseline
  repeatability interval;
- aggregate QPS must not be lower;
- median and p95 latency must not be higher;
- index bytes and resident memory must not exceed the approved baseline unless
  an explicit documented tradeoff is accepted;
- benchmark hot terms must select the same specialized contiguous hot loop
  where the current format uses it;
- ordinary descendant publications must preserve eligible neutral folds and
  expose only their bounded post-coverage tail;
- an unseen cold query may pay only the documented bounded-fragment penalty and
  must asynchronously become fold-eligible without blocking that query.

The goal is not considered complete from exactness alone. A measurable static
performance regression blocks publication.

## Stop Conditions

The redesign stops or is revised if:

- exact fragmented scoring requires unbounded per-query memory;
- extent fanout cannot remain bounded under sustained writes;
- global BM25 statistics cannot be updated without corpus-sized posting
  rewrite while preserving exact ranking;
- MVCC version retirement requires scanning all documents on ordinary writes;
- fully converged performance cannot match the current baseline;
- crash or standby recovery can expose a partially published segment set.

## Required End State

The implementation is complete only when:

1. ordinary maintenance never scans or re-encodes the complete corpus;
2. lexical changes are immediately visible to the exact route, while the
   declared bounded accelerator profile may defer post-baseline candidates;
3. semantic completion is asynchronous and exact;
4. compaction cost is proportional to selected segments;
5. catalog and directory publication cost is proportional to changed terms;
6. query fanout is bounded;
7. a quiescent index's hot working set converges to the existing peak query
   path without a mandatory whole-corpus fold;
8. all correctness, lifecycle, failure, replication, memory, and performance
   gates pass;
9. current product, operations, migration, and API documentation describe this
   same lifecycle without an alternate authority.
