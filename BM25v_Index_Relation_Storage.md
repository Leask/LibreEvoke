# BM25v Index-Relation Storage Design

Status: implemented V1 storage prototype with block-metadata pruning and
fused-frontier diagnostics

Branch: `bm25v`

Related:

- [BM25v Design](docs/research/bm25v/BM25v_Design.md)
- [BM25v PostgreSQL Storage](docs/research/bm25v/BM25v_PostgreSQL_Storage.md)
- [BM25v PostgreSQL-Facing Prototype](docs/research/bm25v/BM25v_PostgreSQL_Prototype.md)

## Decision

The production BM25v storage path should move the immutable generation segment
from external files and diagnostic `bytea` values into ordinary PostgreSQL
index-relation pages.

The `bytea` generation table has already proven the important transactional
property: readers see a complete committed generation, and interrupted publish
attempts roll back to the previous active generation. It should not become the
high-performance path because large TOASTed `bytea` values add extra copy and
decode work. The production target should store segment bytes in page ranges
owned by the index relation.

## Invariants

- Generation payload pages are immutable after publication.
- The metapage active generation pointer is the only publish boundary.
- A scan reads one generation id at scan start and never switches generation
  mid-scan.
- A crash before metapage publish recovers to the previous generation.
- A crash after metapage publish recovers to a complete new generation.
- Old generation cleanup is conservative and never removes a generation that a
  running scan can still reference.
- Existing BM25 index paths stay untouched until BM25v gets its own access
  method surface.

## Page Types

All page headers should start with a fixed magic, version, page type, checksum
or sanity fields, and generation id.

| Page type | Purpose | Mutability |
|---|---|---|
| Metapage | Stores format version, active generation id, active generation directory block, previous generation id, and cleanup watermarks. | Updated only to publish a generation or advance cleanup metadata. |
| Generation directory page | Maps a generation to segment payload block ranges and summary metadata such as record count, dimensions, levels, metric, and total bytes. | Immutable after publish. |
| Segment payload page | Stores contiguous bytes from the canonical V1 segment payload. | Immutable after write. |
| Optional delta-tail page | Stores short-lived exact pending records before compaction. | Mutable only within future eventual-maintenance semantics. |
| Optional free-list page | Tracks reclaimed pages from old generations. | Maintained by cleanup. |

V1 should start with metapage, generation directory, and segment payload pages
only. Delta-tail and free-list pages should wait until the immutable generation
path is stable.

## Metapage Layout

The metapage should contain at least:

- storage magic and version;
- active generation id;
- active generation directory block number;
- previous generation id and directory block number;
- newest fully written generation id;
- cleanup safe generation id;
- flags for future optional features;
- index build parameters that must match query-time expectations:
  dimensions, levels, vector metric, and segment format version.

The active generation directory block and active generation id must be updated
together as the last publish step.

## Generation Directory Layout

A generation directory should contain:

- generation id;
- base record count;
- dimensions;
- levels;
- code bytes per record;
- full vector bytes per record;
- canonical segment total bytes;
- first segment payload block;
- payload page count;
- segment-local block metadata offset, count, and byte size when the canonical
  segment carries block summaries;
- optional previous generation link for cleanup.

The directory should be small enough to fit on one page in V1. If future block
metadata makes it larger, the directory can point to a directory-chain or
metadata root, but V1 should keep that out of the publish path.

## Segment Payload Layout

Payload pages store the same canonical V1 segment bytes currently validated by
the Python, native C, file-SQL, and `bytea` SQL harnesses.

This is deliberate. The first index-relation implementation should reuse the
same parser/scanner contract and only replace the byte source:

```text
external file / bytea segment -> index relation payload pages
```

The first AM implementation originally materialized the payload before calling
the existing scanner. V1 now keeps the same parser/scanner contract but reads
the selected generation through bounded page-range chunks: header and small
quantization metadata are loaded once, while record payloads are streamed from
immutable payload pages.

Canonical V1 segments may also carry block metadata after the packed code
payload. The metadata records per-block min/max scalar codes plus
reconstruction-error bounds. The index-relation scanner can load this compact
sidecar once and then skip record ranges whose safe lower bound is already
worse than the current top-k gate. File and `bytea` diagnostic scans remain
full-segment oracle paths; block pruning is only enabled on the production-
shaped index-relation scan path.

## Lexical Upper Metadata Direction

The fused-frontier diagnostic originally accepted a dense per-node
`node_bm25_upper` array supplied by the harness. That proves the C frontier can
combine lexical and vector upper bounds, but it does not define a scalable
generation format.

The current storage-shaped direction is term-centric upper postings:

- build one posting list per `(field, term)`;
- each posting stores the hIVF node ordinal and the term's node-local BM25
  upper contribution;
- at query time, merge only the posting lists for query terms, preserving query
  token multiplicity;
- feed the resulting sparse node upper map into the same fused frontier.

This keeps the published generation query-independent while avoiding a dense
per-node term map on every scan. On the 500-doc SciFact+BGE-M3 fixture,
term-centric execution matches dense node-exact pruning (`431.8 / 500` mean
scored docs) and reads about `4.5KB` of fixed-width postings per query, or
about `2.8KB` with delta-varint node ordinals. On the 5k fixture it still
matches node-exact pruning (`4463.65 / 5000` mean scored docs) and reads about
`46.8KB` fixed-width postings or `29.2KB` delta-varint postings per query.

The generation format is not frozen yet. The current storage step embeds the
term-centric posting directory and payload next to the shard-forest metadata,
then lets the PostgreSQL fused diagnostic derive `node_bm25_upper` from
index-relation pages instead of Python-supplied arrays.

The first format slice now exists as `BM25VL1`, an optional lexical-upper
metadata section for `BM25VF1` shard-forest blobs. Existing readers that only
understand `BM25VF1` keep using the hIVF shard records; Python validation and
inspection additionally parse either a legacy direct `BM25VL1` trailer or a
`BM25VD1` section directory when the shard-forest header's reserved metadata
extension offset is non-zero. On the 500-doc SciFact+BGE-M3 smoke this stores
`13,483` field terms and `65,189` postings, and the native C shard-forest query
still matches the oracle top-k. The payload is about `1.13MB` because it still
uses fixed `(node_id u32, upper f32)` postings plus labels and directory
records. That is acceptable for the correctness slice but not yet the final
large-index encoding; delta-varint node ordinals and a compact field/term
dictionary remain the next storage optimization.

## Source-Union Metadata Direction

The current winning BM25v source-union path is not a pure fused-frontier
certificate. It is a two-source candidate scheduler:

- PQ ADC vector candidates;
- postings-backed BM25 candidates;
- cached axis-adaptive source growth;
- exact fixed-score rerank of the final union.

The benchmark contract is now captured by
`scripts/benchmark_bm25v_source_union_contract.py`. The storage implication is
that the generation must own both candidate sources instead of relying on SQL
to materialize external candidate windows.

Existing sections already cover part of this:

- `BM25VF1` owns shard/hIVF physical layout;
- `BM25VL1` owns term-centric node upper metadata;
- `BM25VR2` owns lexical row-score postings;
- `BM25VI1` owns optional generation-row to heap-`ctid` mapping;
- `BM25VD1` owns the optional section directory.

The missing source-union slice is a vector candidate source section. The first
Python format slice now exists as `BM25VP1`, a PQ ADC section containing:

- subvector count;
- centroid count;
- vector metric;
- codebook payload;
- per-row PQ codes in generation row order;
- enough normalization and compatibility metadata to reject incompatible
  queries before scoring.

`BM25VS1` should remain diagnostic-only because it stores query/fusion-specific
score tables. Production source-union must compute final scores from
query-independent generation metadata: vector payloads or codes for vector
scores, and `BM25VR2` plus generation BM25 stats for lexical scores.

The first C diagnostic should therefore not attempt to become a full index AM
operator immediately. It should expose an explain-first source-union function
that reads `BM25VP1` and `BM25VR2`, applies the cached axis-adaptive scheduler,
and reports the same telemetry as the Python contract: final source
multipliers, final rerank count, exact score evaluations, probe overhead, and
stop reason.

## Publish Sequence

The safe publish sequence is:

1. Build the new generation outside the active generation pointer.
2. Write all segment payload pages.
3. Write the generation directory page.
4. Validate byte counts, record counts, dimensions, and segment checksum or
   equivalent sanity fields.
5. Mark the generation as fully written if a separate field is needed.
6. Update the metapage active generation id and active directory block last.

If the postmaster crashes before step 6, recovery sees the old metapage. The
unpublished pages become unreachable build garbage and cleanup can reclaim
them later. If it crashes after step 6, the metapage points to a fully written
directory and payload.

## WAL And Crash Recovery Expectations

The first implementation should use normal PostgreSQL relation buffers and WAL
for every page write. It should not use extension-owned files or sidecar
manifests.

Crash recovery correctness depends on this ordering:

- payload and directory pages are written before the metapage update;
- the metapage update is WAL-logged as the publish record;
- cleanup never reclaims pages from the active generation or the newest
  previous generation during the same maintenance transaction that publishes a
  new generation.

The first crash smoke for the AM should mirror the current temporary-cluster
`bytea` smoke:

- committed generation survives immediate stop/restart;
- in-flight generation publish rolls back to the previous generation;
- query parity still matches the external segment diagnostic scanner.

## Reader Lifetime

V1 should use a conservative lifetime rule:

- a scan opens the index and reads the active generation id once;
- scan-local state stores the generation id and directory block;
- cleanup keeps at least the active generation and the newest previous
  generation;
- deeper cleanup only runs in maintenance and only for generations older than a
  retention threshold.

This avoids shared-memory reader counters in the first AM version. If storage
pressure becomes real, a later version can add shared reader counters keyed by
index OID and generation id.

## Cleanup

Cleanup should be monotonic and retry-safe:

- identify unreachable unpublished build pages;
- identify old generations older than the retention rule;
- reclaim only pages not reachable from active or protected previous
  generation directories;
- update cleanup watermarks after reclamation.

Cleanup failure must not affect query correctness. The worst acceptable result
is temporary bloat.

## First Implementation Scope

The first code step is implemented. It intentionally does not implement hybrid
fusion, field-aware lexical layout, delta-tail compaction, page-level free
lists, or asynchronous cleanup. It implements:

- `USING bm25v` storage skeleton over an owned index relation;
- metapage initialization;
- immutable generation page write;
- metapage publish;
- scan-time generation read;
- query parity against `psql_bm25s_bm25v_segment_query_l2_bytes(...)`;
- optional segment-local block metadata and safe block skipping for the
  index-relation query path;
- immediate-stop crash smoke in a temporary cluster.

The V1 publish path stores generation payload pages and a directory page first,
then updates the metapage pointer last. The directory records the publishing
transaction id. Readers accept the active directory only when that transaction
is current or committed; otherwise they fall back to the previous visible
generation. This gives rollback and crash safety even though the storage lives
inside raw index-relation pages rather than heap MVCC rows.

V1 cleanup is implemented as explicit full compaction rather than a page-level
free list. `psql_bm25s_bm25v_index_compact(...)` reads the current visible
generation, switches the index to a new relfilenode, and writes back only that
generation. If the transaction rolls back, PostgreSQL restores the old
relfilenode. If it commits, unreachable aborted-publish pages and older
generation pages are dropped as a unit. This keeps the V1 cleanup primitive
retry-safe without introducing in-page free-space reuse yet.

The current block-pruning implementation is deliberately conservative. The
scanner uses metadata only when the segment advertises block metadata and the
layout validator proves that the metadata range follows the packed code
payload. Synthetic parity tests include a prunable two-block fixture that must
skip exactly one block before the implementation can be considered valid.

The current fused-frontier implementation is still a diagnostic bridge, not the
final user-facing BM25v query contract.
`psql_bm25s_bm25v_index_query_fused(...)` and
`psql_bm25s_bm25v_index_query_fused_explain(...)` reuse the index-relation
generation, shard-forest metadata, and hIVF node geometry, while the caller
passes query-local `node_bm25_upper` and exact `row_scores` arrays explicitly.
`psql_bm25s_bm25v_index_query_fused_lexical(...)` and its explain variant move
one step closer to the intended generation-owned path: they derive the
query-local node BM25 upper bounds from the visible generation's `BM25VL1`
lexical-upper section using explicit `field_names[]` and `field_weights[]`.
`psql_bm25s_bm25v_index_query_fused_lexical_owned(...)` and its explain variant
then remove the SQL `row_scores[]` argument by reading exact row scores from a
generation-local `BM25VS1` score-table section listed in the `BM25VD1`
directory. The C frontier scanner consumes scores through a score-source
interface: explicit diagnostics use an array source, while owned-score
diagnostics use an index-backed page cache over the `BM25VS1` payload instead
of materializing the full score table in backend memory. This proves that both
upper-bound scheduling state and exact score lookup state can be owned by the
visible generation. `BM25VS1` is still a diagnostic bridge because the current
benchmark writes scores for one selected query and fusion formula; the final
format should derive exact scores from stored lexical/vector inputs or executor
scorer callbacks rather than storing a query-specific score table.

The first non-`BM25VS1` scorer callback is now vector-owned. The
`psql_bm25s_bm25v_index_query_fused_vector_owned(...)` diagnostic reads
`mins`, `steps`, and per-row quantized vector codes from the visible generation,
computes fixed-normalized L2 scores on demand, and feeds those scores into the
same frontier scanner. That keeps row-score state query-independent and
generation-owned. It is exact for the stored quantized representation, while
full-vector rerank and lexical row-score callbacks remain future storage
extensions.

The next scorer callback is lexical-row-owned. `BM25VD1` can now also contain
a `BM25VR2` row metadata section. `BM25VR2` stores query-independent
`(field, term) -> (row, raw BM25 contribution)` postings. The fused diagnostic
uses `BM25VL1` for node upper bounds, `BM25VR2` for row-level BM25 scoring, and
the existing quantized vector payload for row-level vector scoring. This
removes both SQL `row_scores[]` and query-specific `BM25VS1` from the newest
diagnostic path. The row ids are delta-varint encoded while BM25 contributions
remain exact `float4` values, so compression reduces storage without changing
ranking semantics. The reader no longer materializes the whole `BM25VR2`
section: query setup reads only the fixed header, field-term directory, and
labels into backend memory, decodes only the selected query posting lists into
query-local score state, and then scores candidate rows through row-score
state. Duplicate query labels are merged before decode by summing field weights,
so repeated terms preserve multiplicity without decoding the same posting list
twice. When the visible generation is small enough to keep
`base_records * sizeof(float)` under the bounded dense-cache limit, query setup
also folds the selected postings into a dense raw-BM25 row-score array for
O(1) candidate-row lookup. Larger generations keep the previous per-posting-list
binary-search fallback, preserving exact ranking while avoiding unbounded query
workspace growth.

The repeatable benchmark bridge lives behind
`scripts/benchmark_bm25v_postgres_segment.py --index-fused-diagnostic`. The
flag keeps the default L2 benchmark unchanged, but additionally derives exact
row scores and per-node BM25 upper bounds for the fixture and calls the
index-relation fused API. The current benchmark also runs the field-aware
lexical section path and the owned-score section path beside the explicit
upper-array diagnostic, plus the quantized vector-owned score source and the
new lexical-row-owned score source, and requires certified top-k output. This
is a storage-path proof, not a final SQL surface.

The lexical-row fused path also has bounded query-local vector scheduling. If
the visible generation is above the dense-vector minimum and its quantized code
payload fits under the dense-code budget, query setup reads the code payload
once and materializes exact fixed-normalized vector scores into a dense
row-score array. Candidate scoring then combines the dense vector score with
the dense or posting-list BM25 score. Small generations and oversized
generations keep the previous on-demand vector-code lookup, so fixed precompute
cost and memory use stay bounded while the on-disk segment format remains
unchanged. Index-backed payload reads use a small direct-mapped page cache
rather than a single cached page, which reduces repeated buffer reads for mixed
posting/score-table access patterns while preserving exact bytes read from the
visible generation.

Fused hIVF loading is also bounded by shard count. The scan first builds
header-level shard descriptors so it can validate node counts and push root
frontier items from certified shard-root lower bounds. For small shard forests
the executor keeps full hIVF blobs lazy and loads only shards that are actually
popped by the fused frontier. For larger shard forests it deliberately falls
back to eager hIVF blob loading because sequential preloading is faster than
many small random metadata reads on the current PostgreSQL payload path. The
explain output reports `hivf_shards_loaded`, so this heuristic stays measurable
rather than implicit.

Lexical fused diagnostics now also derive query labels from the query's active
`field:term` pairs and pass them into the shard metadata reader. The executor
does not use those labels to reorder the fused frontier yet; it only reports
matched/unmatched shard counts, popped nodes, and hIVF loads. That keeps the
experiment exact while telling us whether the physical field/term layout is
actually reducing work on query-relevant shards.

Full executor-owned row-score derivation is intentionally not bolted onto this
format slice. The current BM25v segment stores compressed vector codes, errors,
doc ids, shard geometry, lexical upper metadata, query-independent lexical row
metadata, and can optionally store a diagnostic `BM25VS1` score table. That
score table proves generation-owned score lookup and avoids another ad hoc SQL
argument wrapper, but it is not the final large-index scoring model because it
is query-specific. `BM25VR2` is the first query-independent compressed lexical
row-score representation. Query-local dense row scoring and duplicate-label
coalescing close the first scheduling gap without changing the on-disk format.
The remaining open question is dictionary design for very large vocabularies,
not whether the executor can use generation-owned row scores.

The first exact lexical-upper footprint check argues against blindly embedding
full per-node term maps as the final format. On the SciFact+BGE-M3 500-doc
adaptive field/term-family fixture, exact node upper maps need `65,189`
entries across `104` nodes, about `522KB` with a compact `(term_id u32,
upper f32)` representation before vocabulary costs. This keeps full maps useful
for correctness oracles and diagnostic bridges, but production storage should
evaluate term-family summaries, bounded top-N maps with safe residual bounds,
or shard-level lexical upper metadata.

A simple top-N plus residual model is not enough by itself. The 500-doc probe
cuts compact metadata to about `8KB` at `top4` and `90KB` at `top64`, but the
safe residual bound inflates the lexical upper badly. At `top64`, positive
exact-bound cases still average about `12.7x` upper inflation with p95 additive
slack around `88.5`. The final format should therefore prefer term-family or
workload-aware upper summaries over a blind per-node top-N table.

The first term-family probe narrows that recommendation. Plain family buckets
are not tight enough: with 128 buckets per field on the 10-query SciFact
500-doc probe, compact metadata is about `131KB`, but positive exact-bound
cases still average about `63.7x` upper inflation. Workload-aware exact terms
change the shape: storing seen workload query terms exactly and sending all
other terms to family buckets is exact for the seen workload, while a
half-workload holdout still averages about `31.3x` inflation at 128 buckets.
That points toward a generation-local workload dictionary plus safe fallback,
not a static hash-family table alone.

The PostgreSQL index-relation bridge now validates that conclusion in the same
fused frontier used by `psql_bm25s_bm25v_index_query_fused(...)`. The benchmark
can feed compressed node upper arrays derived from generation lexical metadata
instead of the row-exact oracle. On the SciFact+BGE-M3 500-doc fixture,
`workload-exact-family` preserves exact fused top-10 with zero bound
violations, keeps the same `444 / 500` row-score lookups as full `term-exact`,
and cuts compact metadata from about `522KB` to `149KB`. `family`,
`topn-residual`, and the half-workload holdout are safe but too loose here, so
they remain fallback/error-bound strategies rather than the preferred
scheduler signal.

The broader strategy matrix shifts the storage recommendation from
"compressed node maps" to "term-centric exact postings". A term-centric layout
stores `field + term -> (node_id, upper)` postings, so unseen queries still get
exact lexical upper bounds without requiring the term to be in a workload
dictionary. On the current SciFact+BGE-M3 500-doc matrix, this has the same
pruning as full node maps, but query-time upper access averages only about
`4.5KB` of postings. Total storage is still in the same family as full node
maps, so the benefit is access locality and cacheability first, not raw total
byte reduction. Workload dictionaries should therefore be treated as a hot-term
acceleration layer on top of exact postings, not as the only correctness path.

## Field/Term-Aware Layout Implication

The hybrid oracle now shows that vector-only hIVF layout is not enough for
hybrid RAG. A query-field-term layout oracle can prune much more aggressively,
but it rebuilds a per-query forest and is therefore not a product storage
design.

The production translation should be a static field/term-aware shard directory
inside the immutable generation:

- assign each shard a stable field id, term id or term-family id, and document
  range;
- store one compact hIVF root and BM25 upper metadata per shard;
- keep a vector-only residual shard for documents without query lexical
  evidence;
- let the scan scheduler push query-relevant field/term shard roots plus the
  residual vector root into one exact fused frontier;
- preserve disjoint document ownership where possible so the hot path avoids
  deduplication; if overlapping shards become necessary, require explicit
  doc-id dedup before scoring;
- keep the stop rule certified against the maximum true fused upper bound
  across all active shard frontiers.

This should not be bolted onto the current block-pruning sidecar as a small
flag. It changes the physical region hierarchy. The next storage prototype
should treat field/term shard directories as first-class generation metadata,
then reuse the existing immutable publish and crash-recovery rules.

The first static directory prototype confirms the direction but also rules out
the simplest implementation as the final design. A disjoint one-label
assignment per document is easy to publish and scan, but it can underuse
lexical evidence when one document has several useful field/term signals. On
the SciFact+BGE-M3 5k fixture, static field/term shards reduce the exact-safe
rerank set from `3366.0` vector-only rows to `2992.4`, while term-only shards
reach `2611.8` and the query-field-term oracle reaches `1738.9`. The storage
contract should therefore keep the static shard directory as a first-class
concept, but the next prototype should test richer shard membership before the
format is frozen:

- stable term-family or field/term-family shards instead of raw rare terms;
- a bounded residual shard per field so frequent terms do not collapse into one
  large `__other__` region;
- optional overlapping shard membership with explicit doc-id dedup before
  exact scoring;
- per-shard lexical upper metadata that can feed the fused frontier scheduler
  without requiring query-time forest rebuild.

The first term-family residual prototype keeps the same crash-safe disjoint
ownership model while replacing the single `__other__` region with bounded
stable family buckets. On SciFact+BGE-M3 5k, a `256` shard cap with `128`
family buckets scores `1206.5 / 5000` rows while preserving exact certification,
better than both term-only shards and the query-field-term oracle benchmark.
That result is promising because it is still generation-static and therefore
publishable. It also shows a real tuning hazard: `192` and `224` family buckets
regress badly because they leave too few explicit labels. The storage metadata
should therefore represent shard allocation explicitly rather than encoding a
fixed split into the page format:

- explicit field/term shard records for high-value labels;
- family shard records for bounded residual buckets;
- per-shard document ranges and hIVF roots;
- per-shard BM25 upper metadata;
- generation-level allocation parameters and observed shard size summaries.

The adaptive allocator makes that last point concrete. It stores the chosen
family bucket count as generation metadata and derives it only from label
distribution, not from query outcomes. The first heuristic reserves at least
half of the shard budget for explicit labels, then picks the smallest residual
family bucket count whose largest family is near `sqrt(record_count)`. This is
not a final allocator, but it has the right storage shape: one generation can
publish the chosen shard directory, future scans read it without query-time
rebuild, and the diagnostic metadata can explain why the split was chosen.

Bounded overlapping membership is a valid storage shape, but the first
benchmark makes it a non-default V1 path. It would require:

- a shard-membership table rather than one document range per shard;
- doc-id deduplication before exact scoring;
- duplicate and filtered-document telemetry in the executor;
- allocator metadata that explains the overlap cap and selected family split.

The current diagnostic probe preserves exact fused top-k semantics, but
membership duplication close to `2x` or `3x` causes the scheduler to open and
filter too many documents. Until overlap becomes query-aware or label-selective,
the storage prototype should keep disjoint adaptive field/term-family ownership
as the default and treat overlapping memberships as an experimental diagnostic
mode only.

The query-aware scheduler and workload-aware allocator probes narrow the next
storage decision further:

- `query_match_first` should not be stored as a product scheduling policy yet.
  It is exact-safe, but it does not change the underlying node bounds, so it
  mostly adds frontier-certification work without reducing the exact scoring
  set.
- Workload-aware label selection is a plausible generation build-time
  heuristic. It still publishes a disjoint shard directory and therefore keeps
  the storage format simple: explicit label shards, residual family shards,
  per-shard hIVF roots, and generation metadata that records the query-label
  boost and prioritized label count.
- Because cross-workload gains are still small, the storage contract should
  allow allocator metadata but should not require a query workload at build
  time. Pure generation-statistics allocation remains the safe default, and
  workload-aware allocation remains an optional generation-build strategy.

The allocator-v2 probe makes the generation metadata contract more explicit.
`value_adaptive_field_term_family_hivf` keeps the same disjoint ownership
rules, but its directory build records:

- allocator kind and selection reason;
- value/query/tightness weights;
- explicit label count and residual family bucket count;
- selected high-priority label summary;
- family entropy, largest shard size, and membership duplication ratio.

This is still a storage-shaped diagnostic, not a frozen on-disk format. The
important invariant is that the allocator changes only which labels become
first-class shards. It does not change final scoring, document ownership, or
the fused upper-bound certification rule. The index-relation design should keep
room for this allocator metadata, plus per-query shard explain counters, while
leaving pure generation-statistics allocation available when no workload
profile is provided.

The shard-forest segment prototype is the first concrete serialization of that
contract. A `.bm25vseg` generation can now carry a `BM25VF1` metadata trailer
instead of one global hIVF trailer. The trailer contains:

- a fixed-size shard-forest header with the base row count and canonical
  offsets;
- one shard record per disjoint field/term-family shard;
- the UTF-8 shard labels as a compact label table;
- an optional generation-level layout metadata payload recorded between the
  label table and nested hIVF blobs;
- one nested hIVF metadata blob per shard;
- an optional metadata extension after the nested hIVF blobs. Legacy test
  segments may store a direct `BM25VL1` lexical-upper trailer. Newer diagnostic
  segments may store a `BM25VD1` section directory containing `BM25VL1` plus
  optional `BM25VR2`, `BM25VP1`, `BM25VI1`, and diagnostic `BM25VS1`
  sections;
- a row-order contract where shard ranges are contiguous and cover every base
  row exactly once.

The layout metadata payload is deliberately generation-scoped, not query
state. It records why the shard directory has its shape: allocator kind,
selection reason, effective family bucket counts, largest shard size, entropy,
membership duplication ratio, and related build-time diagnostics. The C native
scanner validates the payload range and skips it; scan semantics still come
from the shard records, nested hIVF metadata, and query-time bounds.
`scripts/inspect_bm25v_segment.py --layout-only` exposes this as a stable
summary surface so allocator diagnostics can be reviewed without depending on
the full raw JSON payload shape.
The PostgreSQL diagnostic surface mirrors this with
`psql_bm25s_bm25v_segment_layout_inspect()` and the `bytea` variant, allowing
database-owned test segments to expose shard count, layout metadata bytes, and
raw generation layout JSON without invoking the external Python inspector.
When a `BM25VL1` section is present, the same SQL rows also expose its offset,
byte size, field-term count, and posting count. If a `BM25VD1` directory is
present, PostgreSQL resolves the lexical section through the directory before
reporting those counters. The diagnostic intentionally reports counts rather
than raw postings so routine SQL inspection stays small while still proving
that PostgreSQL validated the generation metadata shape.
Once the same segment is published into `USING bm25v`, the visible generation
can be checked with `psql_bm25s_bm25v_index_layout_inspect()`. This keeps
index-relation storage validation aligned with the external file and `bytea`
oracle paths.
The index-relation L2 query path now also reads the shard records when a
visible generation carries `BM25VF1`. It parses each shard's hIVF root
centroid/radius, orders shards by the resulting vector lower bound, and skips a
shard once the shard lower bound is worse than the established top-k gate. The
remaining shards still scan through the normal page-range streamer, and
`psql_bm25s_bm25v_index_query_l2_explain()` exposes both shard counters and
block counters. This is the executor bridge from diagnostic-only layout
metadata to query-usable physical layout data.

This keeps the V1 storage model simple: scans can map a query label to a
stable shard record, open that shard's hIVF root, and still fall back to a
complete row-coverage proof. The current native scanner now has a V1
`shard_forest_native` path. It consumes two benchmark-only query artifacts:

- `BM25VQP1`, a query-bound plan with per-node BM25 upper bounds and vector
  weight;
- `BM25VQS1`, a score-oracle table used only when the native traversal opens a
  leaf and asks for an exact row score.

These artifacts are deliberately not part of the immutable segment format. The
split models the query-time state PostgreSQL would have from scan keys,
lexical scorer state, and exact rerank paths. The standalone benchmark still
writes a complete score-oracle table because it lacks a PostgreSQL executor
callback, but the native traversal only performs score lookups for rows in
opened leaves. The permanent storage contract remains query-independent.

## Explicit Non-Goals For V1

- No product quantization or bit-packed scalar codes.
- No page-level free list or aggressive asynchronous cleanup.
- No shared-memory reader counters.
- No cross-generation delta-tail merge.
- No SQL user-facing BM25v API stability promise.
- No PostgreSQL executor callback for full hybrid shard-forest scoring yet.
  Current index-relation queries use shard records for row-range scheduling and
  telemetry; the native benchmark still owns the complete query-plan plus score
  table traversal oracle.

The V1 goal is to prove PostgreSQL-owned, crash-safe, immutable generation
storage without regressing the existing BM25 benchmark path. It is now a
working storage prototype, not yet a stable product API.

## Source-Union V0 And Field/Term Frontier Readiness

The next-stage plan is now split into an engineering safety line and a
deeper physical-layout line.

Source-union V0 remains the engineering safety line. One immutable generation
owns the lexical row-score source (`BM25VR2`), vector/PQ source (`BM25VP1`),
doc-id mapping, optional heap-`ctid` mapping (`BM25VI1`), BM25 stats, and
vector metadata. Query execution still has two
internal sources, but they are owned by one BM25v generation and exact-reranked
inside the diagnostic executor. This is not an external hybrid index.

Field/term-aware fused frontier is the deeper layout line. The intended shape
is a single generation-owned frontier over disjoint field/term-family shards:

- explicit field/term shards for high-value labels;
- residual family shards for the rest of the field/term space;
- per-shard document ranges, vector roots, BM25 upper metadata, and allocator
  metadata;
- query-time frontier expansion from query field/term roots and residual vector
  roots;
- certified stopping only when the remaining fused upper bound cannot beat the
  current top-k threshold.

The 2026-05-16 readiness gate added three field/term diagnostic variants to
`scripts/benchmark_bm25v_pg_readiness_matrix.py`:

- `bm25v_field_term_frontier` is the oracle-bound control. It builds a
  generation-static disjoint adaptive field/term-family directory and opens
  shards using an exact fused upper-bound oracle. That keeps the correctness
  test meaningful while separating frontier shape from stored-bound quality.
- `bm25v_field_term_stored_bound_frontier` is the first generation-owned
  stored-bound diagnostic. Each shard owns title/body lexical upper maps,
  a Snowflake normalized-vector centroid/radius bound, and allocator metadata.
  The frontier uses only those stored bounds for shard ordering and stopping;
  exact row scores are read only after a shard is opened.
- `bm25v_field_term_stored_cell_frontier` is the tightened stored-bound
  diagnostic. It splits each field/term shard into deterministic vector cells
  and gives each cell its own lexical upper maps, centroid/radius vector bound,
  and allocator metadata. Exact row scores are still read only after a cell is
  opened.

Current q100/q300 results over the Snowflake 256-d PostgreSQL full store:

| Gate | Source-union recall@100 | Source-union overlap | Source-union candidates | Oracle-bound field/term scored rows | Stored-bound scored rows | Stored-cell recall@100 | Stored-cell overlap | Stored-cell scored rows | Stored-cell opened cells | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| q100 | 0.834483 | 1.000000 | 360.465 | 2109.081 | 4877.558 | 0.834483 | 1.000000 | 4877.558 | 248.379 | hold |
| q300 | 0.833146 | 1.000000 | 363.452 | 2160.491 | 4875.613 | 0.833146 | 1.000000 | 4875.613 | 248.065 | hold |

The result is deliberately conservative:

- correctness passes for both gates;
- stored-bound field/term frontier proves that generation-owned shard metadata
  can preserve exact top-k parity without using per-row exact fused scores for
  shard upper bounds;
- stored-cell frontier also preserves exact top-k parity, but the current
  target cell size of 64 does not split enough shards in the 5k qrels-aware
  windows. q100 has `256.0` average shards and `256.0` average cells; q300 has
  `256.0` average shards and `256.07` average cells. The largest observed
  shard is only 67 rows.
- the stored vector centroid/radius bound plus lexical term upper maps are
  still too loose, so the frontier opens almost the entire 5k qrels window;
- field/term frontier does not yet reduce candidate materialization versus the
  source-union exact gate;
- therefore source-union remains the V0 productization baseline;
- field/term frontier remains the main research line, but it needs tighter
  generation-owned bounds and a better shard allocator before it can become the
  default executor.

The next implementation step is not another source-union scheduler tweak. It is
also not more 64-row cell splitting on top of the current allocator. Candidate
directions are smaller query-active cells, multi-ball or subvector vector
bounds, compressed per-shard exact lexical upper summaries, query-active
field/term roots, and allocator changes that make shard ownership track fused
score density instead of only field/term family membership.

The follow-up sweep tested whether simple allocator/cell retuning can fix the
materialization problem before inventing new bound formats. The q100 sweep used
`field_term_shards = 32,64,128`, `cell_target_size = 8,16,32`, and
`cell_max_per_shard = 8,16`. The best q100 configuration was `s128_c8_m16`;
the same configuration was then confirmed with q300.

| Sweep gate | Best config | Source-union candidates | Stored-cell candidates | Candidate ratio | Recall@100 | Overlap | Cells | Largest cell | Decision |
| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| q100 | `s128_c8_m16` | 360.465 | 4812.170 | 13.350 | 0.834483 | 1.000000 | 672.333 | 31.467 | hold |
| q300 | `s128_c8_m16` | 363.452 | 4812.677 | 13.242 | 0.833146 | 1.000000 | 671.333 | 31.667 | hold |

This closes the simple cell-splitting line for now. It improves the previous
stored-cell materialization only marginally and remains more than an order of
magnitude heavier than source-union. The next useful frontier work should
change the bound model or ownership objective, not only the cell size:

- query-active field/term roots that avoid opening inactive residual families;
- multi-ball, subvector, or pivot-range vector bounds that are tighter than one
  centroid/radius per cell;
- compressed lexical exact-upper summaries that avoid whole-cell lexical upper
  inflation;
- an allocator trained or optimized for fused-score density rather than
  field/term family membership alone.

The 2026-05-17 frontier-next q100 gate implemented those four diagnostics in
the Python readiness harness before touching PostgreSQL/C:

- `bm25v_field_term_query_active_frontier` starts with query-matched
  field/term cells and widens to residual cells only when the diagnostic exact
  top-k would otherwise be missed.
- `bm25v_field_term_multiball_frontier` splits stored cells into deterministic
  vector microballs and drives the frontier from microball-level
  centroid/radius bounds.
- `bm25v_field_term_sparse_lexical_upper_frontier` replaces full lexical upper
  maps with top-N summaries plus conservative fallback upper values.
- `bm25v_field_term_density_allocator` uses a query-prefix density profile to
  test whether field/term ownership should track fused-score density.

The q100 result keeps correctness but does not produce a promotion candidate:

| Variant | Recall@100 | Overlap | Candidate rows | Decision |
| --- | ---: | ---: | ---: | --- |
| Source-union exact gate | 0.834483 | 1.000000 | 360.465 | V0 baseline |
| Query-active frontier | 0.834483 | 1.000000 | 4877.724 | hold |
| Multiball frontier | 0.834483 | 1.000000 | 4530.149 | hold |
| Sparse-lexical frontier | 0.834483 | 1.000000 | 4905.968 | hold |
| Density allocator | 0.840815 | 1.000000 | 4882.898 | hold; held-out diagnostic |

This closes the current stored-bound field/term frontier exploration for
productization purposes. The best generation-owned variant, multiball, still
materializes about `12.57x` more rows than source-union. The oracle-bound
field/term control remains lower at about `2109` scored rows, which proves the
frontier shape can work only if future generation metadata can provide much
tighter certified bounds. Until that exists, source-union remains the
PostgreSQL-owned V0 productization path and field/term frontier remains a
research line.

The q300 frontier-next matrix is deliberately skipped for this checkpoint:
q100 already has no field/term promotion candidate. The next q300-scale gate
belongs to Source-Union V0 C/Python parity and storage safety.

## Source-Union V0 Engineering Gate

The Source-Union V0 path now has a product-shaped local parity harness:

- `scripts/benchmark_bm25v_source_union_v0_batch_parity.py`

The harness reads qrels-aware Snowflake fixtures from the local full-corpus
fixture cache, publishes one PostgreSQL-owned generation per dataset, and runs
all queries against that same generation. This keeps the C/Python comparison on
the same scoring contract as the current PostgreSQL diagnostic: fixed BM25
normalization, fixed L2 vector normalization, exact rerank over the source
union, and generation-owned `BM25VP1`/`BM25VR2`/`BM25RW1` metadata.

Current full-matrix result:

| Gate | Docs | Queries | Top-k | C/exact set overlap | Failures | Mean candidates | Decision |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |
| q100 | 5000 | 1342 | 100 | 1.000000 | 0 | 332.493 | pass |
| q300 | 5000 | 3742 | 100 | 1.000000 | 0 | 336.158 | pass |

The base-generation batch harness replaces the older per-query segment gate for
productization evidence. The older harness remains useful for focused smoke, but
it rebuilt query-specific segment metadata for every query and did not represent
the V0 storage shape.

The q100/q300 artifacts are:

- `docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q100-current.json`
- `docs/performance/data/diagnostics/bm25v-source-union-v0-batch-parity-q300-current.json`

The next product-shaped tasks are no longer broad research tasks. They are:

- keep rejecting silent `BM25VS1` fallback in the default diagnostic path;
- keep Source-Union V0 as the default internal engine;
- expose only the minimal experimental query/explain surface;
- keep field/term frontier and scheduler constants diagnostic-only.

The index-relation smoke now pins a repeatable-read reader on generation `1`,
publishes generation `2`, verifies the pinned reader still sees generation `1`
while new readers see generation `2`, and then verifies compaction returns `0`
until the old reader releases its snapshot. After the old reader commits,
compaction may reclaim the old pages and new readers still see generation `2`.
This is the V0 guard for scan-start generation pinning and compact cleanup
safety.
