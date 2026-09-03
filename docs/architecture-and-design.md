# Architecture

II-42 is one PostgreSQL access method with one relation-owned lifecycle. It can
store exact BM25 postings or a unified lexical/semantic posting space, but it
does not split those modes into separate services, indexes, or APIs.

## Product Contract

| Concern | BM25 | `sae = true` |
| --- | --- | --- |
| Access method | `USING ii42` | `USING ii42` |
| Application search | `ii42_query(...)` | `ii42_query(...)` |
| Durable authority | Index relation | Index relation |
| Scoring input | Lexical terms | Lexical and semantic atoms |
| Mutation policy | Realtime, eventual, manual | Eventual-only |
| Model runtime | Not required | Shared workers required |
| Maintenance | Common selector and root publication | Common selector and root publication |
| Drop | PostgreSQL `DROP INDEX` | PostgreSQL `DROP INDEX` |

The stored index options select dispatch. Applications do not choose an
internal scorer or publish model output separately.

## Physical Shape

The current format is page-native v3. PostgreSQL relation pages contain:

- a metapage with the checked root and durable counters;
- a COW manifest that names current immutable objects;
- a COW document/version directory for MVCC identity and retirement;
- lexical and semantic posting extents in one atom namespace;
- a linked L0 containing ordered committed mutations not yet folded into
  immutable extents;
- optional durable folds and impact-specialized read shapes.

One metapage switch publishes a new descendant root. The previous root remains
valid for readers that already pinned it. WAL covers relation changes and root
publication.

```text
checked metapage root
    |
    +-- document/version COW authority
    +-- lexicon and atom directory
    +-- immutable posting extents
    +-- durable folds
    `-- active and pending linked L0
```

Logical sections may occupy many PostgreSQL pages. They are still one index
relation, one root, and one rollback boundary.

## Unified Scoring

In semantic mode, lexical terms and model atoms share one posting namespace.
The query encoder produces weighted atoms, and the page-native scorer adds each
matching impact into one document accumulator before one final top-k sort.

This is not late fusion between a BM25 index and an ANN index. The model
checkout defines atom identity, normalization, and scoring profile before the
posting vector enters the common scorer.

Exact-BM25 rowset functions and operators remain installed for owner-run
diagnostics and regression isolation. They reject semantic-enabled indexes and
are not a second application route.

## Build Lifecycle

`CREATE INDEX` and explicit `REINDEX` are controlled whole-corpus operations:

1. scan one MVCC-consistent heap snapshot;
2. tokenize BM25 input or submit bounded document batches to the shared model
   runtime;
3. build document, lexicon, posting, and fold objects;
4. validate the complete physical closure;
5. publish one checked root.

Builders use in-memory, compact, spill, or semantic-stream strategies selected
from the input shape and configured memory budget. A failed build does not
replace a previously readable root.

## Mutation Lifecycle

Foreground DML never rebuilds the corpus.

### BM25

- `realtime` appends exact lexical state that the exact route reads
  immediately;
- `eventual` reduces foreground work and converges automatically;
- `manual` records staleness for explicit maintenance.

### Semantic-enabled

SAE is eventual-only. Foreground `INSERT` and indexed-column `UPDATE` append:

- exact lexical posting state;
- document/version identity;
- semantic-pending state.

No foreground document inference occurs. The row is lexical-searchable through
the exact route after commit. A compatible bounded accelerator may continue to
serve its older baseline while background work waits for either a debt
high-water mark or the low-debt maintenance interval, so its default
approximate top-k may temporarily omit that row. Shared workers later encode
bounded changed-document batches and append
semantic completion for the same document versions.

`DELETE` and superseded versions become immediately invisible through heap
MVCC. `VACUUM` supplies exact dead-TID retirement so physical statistics and
space can converge safely.

## Maintenance Lifecycle

Each maintenance attempt selects at most one bounded action:

1. complete semantic-pending documents;
2. seal an eligible linked-L0 interval;
3. publish a newer semantic accelerator baseline when its source authority is
   complete enough and no pending seal takes priority;
4. compact selected extents;
5. build or refresh a term-local fold;
6. reclaim objects after the reader fence permits reuse.

The worker captures a root and mutation frontier, builds immutable descendants
without changing current authority, revalidates its inputs, and publishes one
small root switch. Later commits remain in linked L0 and are not consumed by an
older attempt.

Routine maintenance is incremental. Whole-corpus derivation belongs to
`CREATE INDEX`, `REINDEX`, or an explicit repair rebuild.

Query visibility, semantic completeness, accelerator freshness, and shared
residency are separate progress axes. Foreground commits depend only on the
relation authority. Semantic completion adds the configured model signal;
accelerator refresh re-derives no model output and only changes the bounded
query execution shape. A compatible older baseline remains usable with a
bounded stale-baseline bridge while writers and maintenance continue
independently. It is revalidated for deletions and replacements but may omit a
small newer delta until a threshold-triggered or periodic refresh publishes.
The scheduler gives such a due refresh one bounded build opportunity even when
semantic completion remains continuously actionable; retry cooldown then
returns capacity to semantic and structural convergence.

## Query Lifecycle

`ii42_query(...)`:

1. verifies access to the indexed table and rejects unsupported RLS or
   partitioned-parent shapes;
2. reads the index options and selects BM25 or semantic encoding;
3. pins the relation, snapshot, checked root, and visible linked-L0 frontier;
4. for semantic indexes, prefers an eligible immutable accelerator baseline,
   with bounded overfetch and current-row revalidation when stale; otherwise it
   attaches a current exact-root resident fold or opens page-native posting
   cursors; the SAE `tid[]` overload applies statement-local membership before
   accumulation;
5. returns `(ctid, doc_id, score)` in the index's exact or declared
   bounded-approximate scoring profile.

Queries never scan the source corpus or load a model in an application backend.
A converged index selected for preload may expose one pointer-free exact-root
fold in the shared arena. Every backend leases that same image. Semantic roots
with an eligible published accelerator instead keep that immutable baseline
across delta publication and serve it through one bounded accelerator pass.
Accelerator refresh can publish against the immutable manifest while active L0
continues accepting writes; the checked swap preserves that frontier. Other
immutable-root publications defer during the build unless urgent L0 sealing is
needed to protect writer headroom. Resident replacement,
accelerator replacement, and page warming remain background work and never
become a query wait condition.

## Process And Memory Ownership

| Resource | Owner |
| --- | --- |
| Durable postings and roots | PostgreSQL index relation |
| Relation page cache | PostgreSQL shared buffers / OS cache |
| Query scratch | Calling backend, bounded by the query |
| Model sessions and tokenizers | Shared runtime workers |
| Runtime request queues | Postmaster-owned shared arena |
| Exact-root markers, HOT_FOLD, and exact resident fold | Shared arena, disposable |

BM25 can run without the semantic runtime. Semantic-enabled indexes require
`shared_preload_libraries = 'ii42'` and a positive
`ii42.shared_runtime_size`; they fail closed rather than loading model
state in an application backend.

## Correctness Boundaries

- Relation pages and the checked root are authoritative. Warm markers and
  projections are reconstructible accelerators.
- A crash before root publication leaves the old root authoritative; a crash
  after publication sees the complete new root.
- Each statement keeps its pinned root and heap snapshot. Later statements see
  the latest committed root and linked-L0 frontier; long `REPEATABLE READ`
  transactions preserve row visibility, not a historical ranking root across
  statements.
- A standby replays relation pages and may prewarm them, but performs no
  primary-side durable maintenance while in recovery.
- Runtime/model contract mismatch fails readiness and search closed.
- A caller-supplied TID set is an exact membership boundary from the same
  indexed relation and statement snapshot: no out-of-set row can be returned.
  Ranking still follows the selected exact or bounded-approximate SAE route, so
  a stale accelerator may omit an allowed post-baseline row. TID membership is
  query scratch, not another durable index or lifecycle.
- Row-level security and globally ranked partitioned-parent search remain
  unsupported. A caller-supplied TID set is not an RLS policy boundary, and
  independently ranked children cannot provide one global corpus top-k.

## Public Authority

The product surface is intentionally narrow:

- scalar `ii42_query(...)` for planner-native semantic table retrieval and
  `ii42_query(..., k, ...)` for explicit hit retrieval;
- `ii42_index_options(...)` and `ii42_index_status(...)` for configuration and
  readiness;
- `ii42_index_maintain(...)`, `ii42_index_try_maintain(...)`, and
  `ii42_index_maintain_due(...)` for convergence;
- PostgreSQL `DROP INDEX` for relation-owned teardown.

Detailed diagnostic functions are privileged and do not create alternate
storage or query authority.

## Further Reading

- [Convergent segmented index](convergent-segmented-index.md)
- [Index policy](index-policy.md)
- [Maintenance lifecycle](maintenance-lifecycle.md)
- [Shared runtime and residency](shared-runtime-and-residency.md)
- [API reference](api-reference.md)
- [Testing and validation](testing-and-validation.md)

Research, performance, and technical-report documents are maintained as
separate evidence surfaces. Product architecture changes only when current
source, installed SQL, lifecycle tests, and deliberately refreshed evidence
agree.
