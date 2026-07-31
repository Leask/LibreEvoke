# Convergent Segmented Index Implementation Plan

Status: active  
Design authority:
[Convergent Segmented Index Design](convergent-segmented-index-design.md)  
Baseline tag: `ii42-pre-convergent-segments-20260730`

This is the sole dynamic ledger for the storage redesign. Every discovered
correctness, performance, lifecycle, or documentation issue must be recorded
here before it is fixed. An item closes only with reproducible evidence.

## Completion Rule

The plan is complete when:

- every phase below is checked;
- the open-issue table is empty;
- normal maintenance performs no whole-corpus scan or unchanged-row inference;
- a fragmented index remains within the bounded latency contract;
- a fully converged index has no core performance-matrix regression;
- the final code, migration, operations, and test documentation match the
  implementation.

## Phase Ledger

### CSG-0: Freeze Baseline And Design

- [x] Tag the clean pre-redesign `sae` commit.
  - Evidence: `ii42-pre-convergent-segments-20260730` points to
    `9cdeb73149d878e8982f06b164c46a8e85904229`.
- [x] Record the target architecture, invariants, literature, worker policy,
  migration boundary, and performance contract.
- [ ] Capture the current exact core performance matrix and command lines on
  the qualification host.
- [ ] Record current static index bytes, warm RSS, QPS, median, p95, and p99.

### CSG-1: Fragmented-Posting Representation Oracle

- [x] Implement a test-only virtual-contiguous extent reader over the current
  contiguous posting payload.
- [x] Split every term deterministically into 1, 2, 4, and 8 extents.
- [x] Prove score and top-k parity with the current scorer.
- [x] Benchmark extent fanout using the same score workspace and one top-k.
- [x] Reject per-segment top-k or result-list merge implementations.

Acceptance: exact parity at every split and measured latency within the dynamic
query contract. The 250,000-document local oracle reported `1.0062x` at four
extents and `1.0013x` at eight extents with exact checksums. Qualification-host
performance remains part of CSG-0/10, but the representation gate passes.

### CSG-2: Exact Statistics-Neutral BM25

- [x] Factor the core lexical payload into neutral TF/document-length facts and
  an explicit global
  statistics.
- [x] Implement the exact dynamic scorer and bounded lookup-table fast path.
- [x] Compare dynamic exact scores and ranking with current materialized
  impacts across corpus-statistics changes.
- [x] Measure the neutral-path cost and identify the specialization needed to
  recover the current hot loop.
- [x] Keep semantic posting weights independent of lexical statistics.

Acceptance: exact ranking parity after insert/delete statistics changes without
rewriting unchanged postings. The core representation gate passes: base
postings plus an added-document extent reproduce the expanded index exactly.
At 250,000 documents, neutral contiguous is `1.0966x` the materialized-impact
path and neutral eight-extent scoring is `1.1051x`. Persistent neutral segment
serialization moves to CSG-3; the epoch-specialized `1.00x` path moves to
CSG-7.

### CSG-3: Native Segment And Manifest Format

- [x] Implement a standalone little-endian manifest/descriptor codec with a
  whole-manifest checksum and bounded segment count.
- [x] Reject corrupt/truncated manifests, overlapping sequence/page ranges,
  duplicate segment ids, stale impact epochs, and invalid active-L0 state.
- [x] Define the core storage version, manifest, segment descriptor, sequence
  watermark, checksums, canonical payload, and bounded term runs.
  - The existing contiguous lexical CSC can now be converted losslessly into
    a statistics-neutral canonical segment, including immutable document
    versions. Core serialization, directory attachment, and mixed-scorer
    parity pass. Native fresh-build publication is implemented behind the
    explicit qualification switch; default selection remains CSG-I22.
- [x] Bind manifest, directory, and segment payloads to native page ownership.
  - The immutable page-chain envelope now validates object kind, object and
    owner-manifest identity, exact page ordinal/count/used bytes, total bytes,
    object checksum, and header checksum. PostgreSQL relation append/read I/O
    now writes complete WAL-protected contiguous chains under the relation
    extension lock. Root publication uses the WAL-protected metapage switch.
  - Manifest v4 now carries complete immutable object references for the term
    directory and both fold surfaces. A block range without exact object size,
    checksum, identity, and owner is no longer publishable.
  - A published-closure validator now proves that the manifest object, every
    derived surface, and every segment payload are owned by the same manifest,
    lie below one block high-water mark, and do not overlap.
  - Manifest v5 requires one immutable query-contract object. Its checked
    codec preserves BM25 parameters, empty-token identity, and the optional
    text vocabulary without retaining a duplicate legacy posting matrix.
  - A sealed-snapshot loader now reads and validates the published manifest
    closure, every payload chain, optional fold chains, query contract, and
    term directory. It reconstructs only scorer/query metadata and one
    directory-backed read view and attaches both linked-L0 frontiers.
  - A serialized bundle writer now appends query contract, canonical payloads,
    derived directory, and manifest in dependency order, validates the full
    closure below one high-water mark, and returns an unpublished read root.
  - An opt-in fresh-build path now writes that sealed bundle under the AM
    publication lock and atomically switches one clean v3 metapage root.
    Runtime status/signature/byte accounting understand the new authority
    without loading posting payloads. Linked-L0 CRUD is complete; default
    publication remains disabled until CSG-10 product qualification.
- [x] Define stable document-version identity and retirement semantics.
  - The core manifest separates live `visible_document_count` from the
    monotonic `document_slot_count`. One immutable tuple-version slot plus a
    separate transaction-owned retirement is persisted and applied by the
    native MVCC path.
  - Sealed-snapshot attachment now requires exactly one immutable version
    owner for every document slot and reconstructs the PostgreSQL TID map from
    those records. Retirement visibility uses PostgreSQL's safe horizon.
  - Aborted slot reservations now have one strict immutable hole state. The
    codec requires frozen identity with zero TID, length, fingerprint, and
    postings; metadata preserves the monotonic workspace slot while TID lookup
    and scoring ignore it.
  - Immutable frozen retirement records now rebuild one globally sorted,
    duplicate-free bounded retirement set without reading posting runs.
    Attachment invalidates retired TIDs and proves live count/length against
    the manifest; linked L0 retirement replay merges into the same set.
- [x] Define and validate the global term directory and bounded extent
  descriptors, including a hard eight-extents-per-term limit.
  - Appending one immutable segment now derives the next complete directory
    from the validated prior directory plus only the new payload's canonical
    runs. Exact-prefix validation prevents accidental descriptor mutation, and
    the result is byte-equivalent to a full logical rebuild without reading
    any old posting payload.
  - This flat directory remains a representation oracle. It still allocates
    and serializes all vocabulary offsets and extents on every seal; CSG-3B
    replaces that physical publication cost without changing its logical
    result.
- [x] WAL-log segment append/seal and atomic manifest publication.
  - The validated read-root contract now binds one manifest object reference,
    active and optional rotated L0 frontiers, next sequence, and published
    block high-water mark. It also owns one monotonic segment-id allocator so
    rotation never scans the manifest or risks identity reuse.
  - The complete root now has a fixed 200-byte little-endian codec with its
    own checksum. Metapage publication can switch one stable blob rather than
    persisting compiler-dependent C struct padding.
  - The AM metapage now reserves that fixed blob and validates v3 roots
    against the physical relation high-water mark. V3 also rejects any
    simultaneous legacy base/delta/semantic physical authority. Writer
    publication switches the checked root atomically.
  - AM payload health and backend-local cache identity now treat the checked
    root blob as the sole v3 generation identity. Sealed snapshots are freed
    before their owning memory context, while the existing v2 DSM identity is
    unchanged.
  - Fresh pure-BM25 v3 builds now persist the runtime contract digest in the
    immutable manifest, clear every legacy physical-authority field, flush the
    WAL publication LSN, and expose no partially published root.
- [ ] Fail old native formats with `rebuild_required`; do not add experimental
  compatibility translation.

Acceptance: restart and page-validation tests can distinguish active,
unpublished, retired, corrupt, and reclaimable pages without scanning the
relation.

### CSG-3B: Incremental Catalog And Directory Metadata

- [ ] Measure current flat directory and query-contract bytes, seal CPU, and
  WAL growth against fixed changed-term batches as vocabulary grows.
  - A reproducible isolated benchmark now fixes two changed terms while growing
    the initial text vocabulary. The first cold measurements were about 9 ms at
    2,000 terms, 87 ms at 20,000 terms, and 453 ms at 100,000 terms. This proves
    the remaining seal CPU is vocabulary-shaped after sparse payload work was
    removed. After native lookup cutover and append-only mandatory seal, three
    repetitions measured 1.29/1.51/1.93 ms medians at 2k/20k/100k terms.
    WAL/byte qualification remains open.
- [x] Replace the flat authoritative term directory with a checksummed paged
  copy-on-write map keyed by stable term id.
  - A pure core implementation now stores fixed 16-term leaves behind a
    five-level sparse radix root. Canonical little-endian objects carry
    checksums, old roots remain readable, and a three-leaf append wrote only
    three leaves plus their 15 path nodes.
  - Child refs now carry exact page-chain locator, owner, byte count, inner
    checksum, and page-envelope checksum. A bottom-up fake page-store gate
    proves that real child locators can be incorporated into parent checksums,
    the final physical root remains queryable, and no second object-id locator
    table is required.
  - A relation-owned writer now appends leaves and parents bottom-up into real
    WAL-protected page chains. An isolated PG18 probe resolves one term through
    the bounded physical radix path before and after restart. Pending seal and
    bounded compaction now path-copy only touched external leaves/root paths,
    preserve ancestor-owned children, and publish manifest v8 descendants
    without materializing the complete directory. Reachability-based
    reclamation remains CSG-I65.
- [x] Store stable segment/object identity in directory extents so appends and
  bounded compaction do not renumber untouched references.
  - The core map records stable segment ids and materializes the current flat
    segment-index directory only as a differential oracle.
- [x] Move exact raw per-term document frequency from the manifest-wide array
  into the same COW term leaf. Keep only visible document count, total visible
  field length, and statistics epoch as manifest scalar statistics.
  - Raw DF is present in each core leaf. Native manifest v8 seal and
    compaction publish no manifest-wide DF array, while the differential
    accelerator reproduces the exact current frequencies.
- [x] Split the scorer/model contract from an append-only lexical term catalog;
  adding terms must update bounded catalog pages rather than rewrite all term
  strings.
  - The scorer/model contract is now a fixed 96-byte object with no vocabulary
    payload. Immutable catalog blobs own contiguous term-id ranges, and each
    COW term record carries its complete checked catalog ref.
  - Initial publication writes one all-term catalog. A pending seal writes only
    the unseen suffix catalog before its changed COW paths and manifest.
    Numeric ID indexes keep zero catalog refs.
  - Native PG18 evidence grew from 28 to 2,039 terms while retaining the exact
    initial query-contract page, object id, owner, size, and checksum. The
    2,011-term suffix occupied one 43,156-byte catalog rather than copying the
    original strings. Selective compaction retained all four catalog ranges.
- [x] Update only leaves and root paths touched by a seal, compaction, or fold,
  and compare every result with the current flat-directory oracle.
  - The first append differential test matches
    `ii42_term_directory_append_payload()` byte-for-byte and proves prior-root
    isolation, canonical codec round-trip, and corruption rejection.
  - Native pending seal and bounded replacement use the external path-copy
    writers. The flat directory is materialized only as a read accelerator or
    differential oracle, not as publication authority.
- [x] Persist one reconstructible COW lexical byte-to-id lookup for text
  indexes; numeric-id indexes must not carry it.
  - The packed 64-way core and restart-safe external patch contract are
    complete. Manifest v10 now owns the explicit root and immutable hash seed,
    validates their owner/kind/range/published closure, and rejects partial
    metadata instead of falling back to a full vocabulary scan.
  - Native relation-page writing, recursive reachability, fresh build, suffix
    path-copy, unchanged-root reuse, compaction, and term-fold inheritance now
    pass one 45-gate lifecycle. Pending seal now resolves only unique changed
    terms through this root and never materializes the complete vocabulary.
- [x] Keep mandatory pending seal independent of global reclamation inventory.
  - A controlled ablation identified exact reachability inventory as the
    remaining vocabulary-shaped cost after lookup cutover. Seal now publishes
    append-only; reader-fenced interior reuse remains available to compaction
    and fold. Native lifecycle passed 45/45 and real-model eventual SAE passed
    11/11.
- [x] Make routine interior-page reuse proportional to transition evidence.
  - Manifest v11 carries at most 64 canonical, non-overlapping retired block
    ranges. COW publication carries unused prior hints, retires the replaced
    manifest and selected segment payloads, and authenticates the resulting
    set with the manifest checksum.
  - Optional compaction and fold consume only these hints after the existing
    nonblocking old-reader fence and root/high-water revalidation. The new
    manifest itself remains append-only, so a range cannot be consumed after
    its retirement list has already been serialized.
  - Hints are advisory transition evidence, not a second storage authority or
    a complete free list. Overflow drops the smallest ranges; status reports
    both hint range and block counts. Full recursive reachability remains the
    explicit diagnostic/scrub oracle, never ordinary worker input.
  - With fixed 1,664-byte input, three cold compaction medians are now
    1.27/1.27/1.56 ms at 2k/20k/100k vocabulary, versus
    5.74/63.83/285.88 ms before the change. Every run returned the same five
    rows and reused four blocks. Native lifecycle passed 46/46 and real-model
    SAE lifecycle passed 11/11.
- [ ] Keep lookup warm-path performance within the frozen baseline; permit a
  flat image only as a reconstructible accelerator, never publication
  authority.
- [ ] Cover restart, checksum failure, COW cancellation, orphan reclamation,
  new-term races, and physical replication.

Acceptance: ordinary publication reads/writes metadata proportional to changed
terms and bounded COW paths, never `O(vocabulary + extents)` or an
`O(vocabulary)` DF array, while exact query rows and the
one-directory/one-scorer contract remain unchanged.

### CSG-4: Lexical-Immediate Write Path

- [x] Replace durable "temporary delta" authority with an active first-class L0
  segment.
  - The read root is now specified as one metapage snapshot containing the
    sealed-manifest reference plus the active linked-L0 frontier. The
    immutable manifest is not rewritten for every foreground mutation.
  - The core linked-page and frontier codecs now enforce one segment identity,
    monotonic per-page sequence bounds, exact payload checksums, a hard
    1,024-page bound, and valid empty/absent states.
  - Portable checksummed logical mutation records now carry exact
    sequence/document-slot/XID/TID identity and either sorted numeric atoms or
    normalized UTF-8 lexical terms. Independent fragment frames permit one
    logical row to span physical pages without imposing a row-size limit.
    The read root atomically reserves both the next sequence and next
    document slot.
  - Fresh pure-BM25 v3 indexes now append text and numeric UPSERT records to
    the active linked L0. A record that fits the tail publishes the changed
    tail and read root in one generic WAL record. A non-fitting or oversized
    record is written first as one complete unreachable chain and is then
    linked to the old tail together with the new root in one generic WAL
    record. This keeps foreground work row-bounded and never republishes the
    immutable manifest.
  - The page reader follows pending then active chains, rejects cycles and
    frontier drift, validates every page and fragment, reassembles oversized
    records, and proves sequence/record/byte closure.
  - Insert-only L0 records now attach to the same global vocabulary, corpus
    statistics, score workspace, and top-k as sealed segments. New UTF-8 terms
    receive stable cache-local global IDs and numeric terms retain their IDs.
    Current-transaction records are visible only to their owning transaction;
    unresolved, aborted, rolled-back savepoint, and prepared records obey
    PostgreSQL transaction visibility. A snapshot containing unresolved
    transactions is deliberately not reusable from the backend cache.
  - UPDATE/DELETE retirement is query-exact after VACUUM, including
    idempotent repeat VACUUM. Safe pending sealing under an old snapshot is
    now proved; HOT-chain/CTID reuse and default publication remain open.
  - Active-to-pending rotation is now an O(1), WAL-protected metapage switch.
    The old active chain becomes immutable pending, a monotonic id names the
    fresh active chain, and foreground writes continue while queries attach
    both frontiers into one read view. No manifest or payload is rewritten.
  - Manifest v6 segment descriptors now persist the immutable payload owner.
    A descendant manifest can bind and validate an ancestor-owned payload by
    exact object identity, range, byte count, and checksum. This removes the
    ownership dependency that otherwise forced every seal to copy all old
    payloads.
  - The fixed scorer/model contract retains its exact ancestor-owned object
    reference across every compatible copy-on-write publication. Vocabulary
    compatibility is proven separately by complete contiguous catalog coverage
    in the COW term records, so even a seal with new terms does not rewrite the
    contract or prior strings.
  - Pending seal publication now has one checked root transition. It consumes
    the exact monotonic manifest identity, requires a nondecreasing physical
    high-water mark, clears only pending, and preserves the concurrent active
    frontier byte-for-byte. Exact object closure permits immutable and active
    pages to interleave without blocking foreground appends.
  - The COW append writer validates the ancestor manifest/directory and exact
    descriptor prefix, appends only the pending payload, derives one
    replacement directory from old metadata plus that payload, reuses an
    unchanged ancestor query contract, and writes one descendant manifest.
    It intentionally clears optional folds so correctness never depends on a
    stale acceleration surface.
  - The worker now classifies every pending record only behind PostgreSQL's
    safe non-removable XID horizon, preserves aborted slot reservations as
    strict frozen holes, and compiles committed UPSERT/RETIRE records into one
    immutable segment without reopening ancestor posting payloads. A short
    final compare-and-publish lock requires the exact ancestor and pending
    identities while preserving concurrent active writes.
- [x] Append INSERT/UPDATE/DELETE effects in work proportional to the changed
  row.
  - INSERT and the replacement side of UPDATE append one lexical UPSERT
    immediately. Heap visibility hides DELETE and superseded tuple versions
    immediately; VACUUM records each globally dead tuple version as a compact
    transaction-owned RETIRE record without rewriting the sealed manifest or
    postings.
  - Convergent VACUUM now walks only the authoritative document COW leaves and
    the bounded active/pending L0 records. It excludes already frozen or
    unsealed retirements before appending new RETIRE records and never opens
    sealed posting payloads to enumerate TIDs.
- [x] Preserve current-transaction, savepoint, abort, and 2PC visibility.
- [ ] Preserve HOT-chain, CTID-reuse, old-snapshot, and concurrent VACUUM
  semantics.
- [x] Seal L0 by bounded byte/record/age thresholds without reading old
  segments.
- [x] Publish the new manifest atomically.

Acceptance: CRUD is immediately lexical-searchable and foreground work is
independent of corpus size.

### CSG-5: Unified Virtual-Contiguous Query

- [x] Support validated zero-copy segment-local document ids through a base
  offset or immutable local-to-global map.
- [x] Resolve each query term once through a validated global-directory read
  view.
- [x] Scan lexical-neutral and semantic/direct-impact extents into one score
  workspace and one exact top-k.
- [x] Route the native AM scan through the manifest-backed read view.
  - The immutable sealed portion can now be loaded as one checked snapshot.
    It includes scorer metadata and the tuple TID map, but is intentionally not
    exposed as a complete mutable query view until active and pending linked-L0
    frontiers are attached.
  - Ordered and field-aware full scoring now dispatch through one wrapper to
    the canonical mixed read view. One posting cursor now drives legacy CSC or
    segmented extents for filtered, boolean, and phrase candidate generation.
    The isolated PG18 smoke proves sealed and insert-only L0 text/token/ID,
    public search, and native ordered rank parity through restart, including a
    2,000-term record spanning physical pages. V3 still uses a complete mixed
    ranking rather than a specialized sparse hot path, so default builders
    remain disabled until retirement, rotation, and the performance gate pass.
- [x] Apply document-version retirement without a corpus-sized query bitmap.
  - A bounded sorted retirement set is intersected with only the queried
    lexical posting extents to derive exact live DF. Live `N` and total
    document length are replayed from the same transaction-visible records;
    retired TIDs fail visibility and retired scores are cleared. Fold removes
    the temporary intersection cost.
- [x] Add exact manifest/segment/cache identity checks.
- [x] Remove the normal runtime dependency on compiled full-delta cache views.

Acceptance: fragmented native storage passes the full-overlay/full-rebuild
oracle and the bounded fanout performance matrix.

### CSG-6: Tiered Compaction

- [x] Implement geometric size classes and similar-size merge selection.
  - The core now assigns overflow-safe geometric classes from canonical
    payload bytes. The PostgreSQL writer persists them and the worker selects
    four adjacent same-class segments after first handling extent pressure.
- [x] Merge only selected segments and safe retirements.
  - A pure bounded transform now merges one contiguous descriptor range.
    It preserves tuple-version records, aborted holes, frozen retirements,
    posting kinds, and exact four-byte values while leaving every unselected
    payload unopened.
- [x] Bound segments per tier, write amplification, and free-page pressure.
  - Native tier and extent-pressure tests now enforce the eight-segment and
    64-MiB input limits. Reader-fenced reachability inventory reclaims the
    exact trailing suffix and safely reuses eligible interior pages.
- [x] Publish replacement descriptors atomically.
  - The logical directory replacement is complete: selected extents are
    removed, one replacement run set is inserted, and unchanged prefix/suffix
    descriptors are reused with remapped segment indices.
  - The page-level COW writer now loads only a selected payload range, reuses
    all other immutable payloads and the query contract, and writes one merged
    payload, replacement directory, and descendant manifest. Its generic root
    transition preserves active and pending L0 frontiers byte-for-byte.
  - The AM builds outside the append lock, then compares manifest/allocator
    identity and publishes under the short append lock while preserving
    concurrent active writes.
- [x] Reclaim replaced payloads only after a reader-safe fence.
  - Derive one exact current-root physical inventory from the manifest,
    recursive term/document COW references, term-local fold/catalog
    references, and linked active/pending L0 page chains. The disposable flat
    term accelerator is never reclamation authority.
  - Classify physical debt into two distinct classes. Pages at or above the
    checked root high-water mark are unpublished trailing garbage; holes below
    it are retired/interleaved interior debt. Never infer either class from
    object ids or generation ancestry alone.
  - A worker may truncate only trailing garbage after acquiring a nonblocking
    `AccessExclusiveLock`, re-reading the metapage/root under that fence, and
    proving the relation is still longer than the checked high-water mark.
    Foreground readers are never made to wait for cleanup.
    This path is implemented as `segment_tail_cleanup`; an active native
    reader returns `reader_fence_busy`, while the next idle pass truncates the
    exact unpublished suffix.
  - Report exact reachable and interior-unreachable blocks below the
    high-water mark. A later COW action may build an in-memory best-fit
    allocator from that exact complement only after the same nonblocking
    reader fence and current-root revalidation. Reused pages receive Generic
    WAL full-page images; a busy fence falls back to append-only allocation.
    Public status now reports physical, reachable, interior-unreachable,
    trailing-unpublished, unique-range, and observed-reference counts.
  - Test duplicated retained references, recursive ancestor-owned COW paths,
    fold/catalog reachability, non-contiguous L0 chains, trailing crash
    garbage, interleaved interior orphans, concurrent old readers, immediate
    crash recovery, restart, and unchanged rows/scores. The native gate proves
    zero reuse while an old reader holds the index and positive reuse after it
    releases the relation lock.
- [x] Prove sustained writes converge without merging the largest segment for
  every small update.
  - Thirty-two forced one-record rotations stayed within four immutable
    segments and converged to two. Ten geometric tier merges each read no more
    than eight segments or 64 MiB, while exact v2 rows/scores and restart state
    remained unchanged.
- [x] Collate each newly sealed payload term-major and persist checked
  block/extent seek and upper-bound metadata without reading older payloads.
- [x] Prove neutral lexical bounds are conservative across statistics changes
  and specialized/semantic bounds are exact for their declared contract.
  - A core representation oracle now derives bounds over stable global
    document-slot blocks. It passes all five BM25 methods, positive and
    negative query weights, lexical-neutral, lexical-impact, semantic-impact,
    and mapped-run ordering checks against exhaustive per-posting scores.
    Payload/fold codecs persist the checked records and native qualification
    covers both BM25 and SAE.
- [x] Combine folded-prefix and tail block bounds in one global pruning
  schedule and one top-k. Prove that the dynamic path never creates a
  per-segment heap, underestimates a mixed lexical/semantic score, or drops a
  candidate that the exhaustive mixed scorer would retain.

Acceptance: bytes read/written are proportional to selected segments; crash,
cancel, and retry are idempotent.

### CSG-7: Term-Local Structural And Workload Fold Surfaces

- [x] Implement bounded, decayed heavy-hitter heat accounting.
  - Foreground queries must aggregate posting-key observations in a bounded
    backend-local table and flush them only in batches. One query must not take
    the shared generation-cache lock once per term.
  - The shared table is volatile, fixed-capacity, set-associative, and
    lazily decayed. It may lose or evict heat without changing correctness.
    It stores only posting-key ids, root identity, reusable structural-cost
    observations, and aggregate scorer work; never query strings or results.
  - A worker may consume a candidate only after re-reading the current
    manifest and COW term record. Stale root identity, insufficient stable
    heat, no surface reduction, or an unfavorable rewrite-benefit ratio must
    decline the optional fold without blocking mandatory maintenance.
  - The native implementation retains the first 64 unique keys per backend,
    deliberately drops excess wide-query observations, and flushes once per
    32 successful segmented queries. One 4,096-entry, four-way shared table
    uses integer half-life decay and root-local heat. Status exposes flush,
    observation, eviction, candidate, fanout, and query-associated pruning
    counters. An isolated 70-key query gate proved zero shared flushes through
    query 31 and exactly one bounded flush at query 32.
- [ ] Build persistent term-scoped folded prefixes with exact per-term coverage
  watermarks and group selected terms into bounded immutable fold bundles.
  - The v1 fold-bundle codec now preserves lexical TF and signed semantic
    impacts separately, records one complete-boundary coverage per term, and
    rejects mixed coverage, invalid run ordering, and corrupt bytes.
  - Native relation publication, recursive COW reachability, restart-safe read
    attachment, and exact fold-plus-tail scoring now pass. A replacement fold
    removes its covered extents from the selected term record while preserving
    raw DF; unrelated source-segment terms remain reachable. Multi-key bundle
    publication remains open.
  - Single-term workload admission now uses root-stable heat, exact current
    surface reduction, and bounded input bytes to publish through the existing
    COW fold path. Multi-key physical bundling and page prewarming remain open.
- [x] Permit coverage only at complete immutable extent boundaries. Reject,
  split, or fold-forward any compaction replacement that would straddle an
  inherited term-local coverage watermark.
  - Core preflight resolves only leaves touched by the selected payloads and
    classifies each folded term as covered, tail, or straddling. The worker
    tries the original bounded range first, then searches only its already
    loaded subranges while retaining the original extent-pressure objective.
    It evaluates at most eight candidate subranges and stops at the smallest
    legal segment count. A range with no legal subrange defers explicitly
    before merge or page writes; corruption still fails closed.
- [x] Store complete page-chain fold references in COW term records and include
  every referenced bundle in recursive publication closure and reclamation
  reachability; do not add a second object-id locator.
  - COW leaf codec v5 now stores complete immutable object references for both
    fold surfaces. Recursive closure, relation publication, and reclamation
    traversal and exact reader-fenced reclamation now pass native restart
    qualification.
- [x] Admit the same term-local fold as mandatory structural work when hard
  extent pressure cannot be resolved by one bounded whole-segment compaction.
  This path must not depend on heat and must not rewrite unrelated terms.
  - The native worker now first attempts its existing bounded whole-segment
    compaction and then selects one pressured COW term. It advances that term's
    prior neutral fold over the smallest complete segment prefix needed to
    leave at most five source extents. One action is bounded to eight segments
    and 64 MiB, changes only the selected term leaf/root paths, and leaves
    source segments reachable for unrelated terms.
- [x] Prove the active -> sealed -> neutral-folded -> impact-specialized read
  state machine preserves exact rows, scores, ties, and TIDs at every atomic
  root transition.
  - One native sequence published a hot epoch-bound impact image, invalidated
    it immediately with a linked-L0 INSERT, retained exact neutral-plus-L0
    v2/v3 rows and scores, sealed two descendants, folded and promoted the
    changed prefix, then rebuilt the impact image at the new statistics epoch.
    A VACUUM retirement then invalidated the image, converged to a new
    retirement-aware image, and remained exact after cache clear and
    immediate-stop crash recovery.
- [x] Inherit eligible neutral folds across descendant manifest publication;
  ordinary writes must become post-coverage tail events, not global
  invalidations.
- [ ] Rank fold work by measured benefit per rewritten byte and enforce
  per-index/database budgets, including measured pruning slack and avoidable
  candidate work from loose fragment bounds.
- [x] Derive heat from queries but persist only reusable term/atom folds.
  Query-result rows and query strings must not become fold authority. Use
  decay, hysteresis, and a stability estimate so a churning workload does not
  repeatedly rewrite a large posting key.
- [ ] Batch a bounded set of independently admitted, frequently co-accessed
  posting keys into one immutable fold bundle for locality. Preserve per-key
  coverage, bounds, COW references, and invalidation; never persist a
  query-specific candidate or result surface.
- [ ] Measure physical page/object transitions and cache-local colocation
  separately from logical extent count. Extent count remains the hard safety
  bound; optional fold admission must be justified by observed read cost.
- [x] Advance a selected fold from its prior coverage rather than rewriting
  unrelated terms.
  - The core fold-forward transform accepts one prior checked bundle plus only
    the selected term's post-coverage extents and touched payload views. Its
    output matches a direct complete-prefix fold byte-for-byte without opening
    unrelated historical payloads. Native worker selection and restart-safe
    publication now pass for mandatory structural pressure; optional
    heat-based admission and multi-term batching remain open.
- [x] Replace single-prefix attachment and COW identity with a stable major
  fold, one independently referenced minor fold, and a bounded raw tail per
  posting key.
  - COW term-map v6 persists disjoint major/minor coverage and complete object
    references. Cold attachment scores major, minor, and raw tail through the
    same global read view, excludes every covered source run exactly once, and
    includes both fold objects in reachability/reclamation. Core tests publish
    two descendant generations, serialize and reload both levels, and match
    the unfurled score oracle.
- [x] Replace single-prefix *worker advancement* with a stable major fold, one
  geometrically advanced minor fold, and a bounded raw tail per posting key.
  - Native maintenance now plans from effective major/minor coverage, loads
    only the old minor plus selected tail for a carry, and merges major plus
    minor only for promotion. COW publication preserves both independent
    intervals until one checked root switch.
- [x] Prove geometric carry and promotion: minor replacement must normally add
  at least comparable new bytes, while major promotion requires a size ratio,
  mandatory surface repair, or quiet-period workload ROI. Record bytes read
  and written per newly indexed posting under sustained updates.
  - The native gate defers a one-posting tail against a 240-byte minor, admits
    carry only after 328 new posting bytes accumulate, grows that minor to
    568 bytes, and promotes only when it is comparable to the 592-byte major.
    Promotion consumes zero extents and produces one 936-byte major.
- [x] After a quiet interval, promote and prewarm the measured hot working set
  to one major surface per key. Preserve exact rows, scores, ties, and top-k in
  fragmented, major/minor/tail, and promoted states.
  - The one-key native policy promotes a root-stable hot key when ratio or
    workload ROI passes. The writer reads and checks the new immutable fold
    before root publication, warming the exact pages in PostgreSQL shared
    buffers. The 38-gate lifecycle smoke covers every intermediate shape and
    restart.
- [x] Implement optional per-hot-term statistics-epoch impact specialization.
  - Query telemetry distinguishes an exact neutral fold that is eligible for
    specialization from raw extent fragmentation. The shared scheduler admits
    the hot key without inventing a second index or correctness authority.
    One COW leaf/root update publishes a checked impact bundle only after
    lexical tails and both linked-L0 frontiers are empty.
- [x] Select the best exact surface without gaps or duplicate scoring.
  - Cold attach builds one global read plan from disjoint major, minor, and
    post-minor raw-tail intervals. Core and native tests match the unfolded
    score oracle exactly.
- [ ] Persist fold descriptors across restart and use them as a bounded shared
  cache preload list; volatile heat state is not correctness state.
- [ ] Keep persistent fold state and volatile page warming separate. Build and
  validate a replacement hot fold under its old root, prefetch only within
  residual memory/I/O budgets, then publish one COW term-root update. Cache
  eviction must affect latency only.
- [ ] Test the fold validity matrix for lexical UPSERT, RETIRE, semantic
  completion/quarantine, statistics-epoch change, segment compaction, restart,
  cache eviction, and contract change.
- [ ] Enforce SILK-style residual-capacity admission and object-boundary
  preemption under query, semantic-freshness, L0, fanout, and free-space
  pressure.
- [x] Keep full neutral fold as an explicit qualification/REINDEX operation,
  never a normal worker convergence requirement.
  - Normal structural and workload actions select one touched posting key and
    bounded complete extents. Static one-segment construction remains a
    benchmark/REINDEX control, not a worker action.
- [ ] Demonstrate that a quiescent skewed workload converges its hot posting
  keys to the contiguous scorer baseline while cold keys remain bounded
  fragmented, and record warm/cold median, p95, p99, CPU, I/O, and bytes
  rewritten.
  - Focused local evidence now covers the hot-key half: three independent
    40,000-document PG18 runs preserved exact rows/scores, held three-extent
    p95 to a median `1.042x` static, and returned folded p50/QPS to
    `1.003x`/`1.000x` paired static. Cold distributions, CPU/I/O, SAE, and
    qualification-host scale remain open.
- [x] Exercise the three-state performance contract: freshly committed
  fold-plus-tail, structurally converged bounded extents, and
  workload-converged folded/specialized hot paths. Require exact rows and
    scores in all states and baseline peak performance after quiescent hot-set
    convergence.
  - The paired local matrix covers static, fragmented, neutral-folded,
    impact-specialized, and legacy materialized-impact controls. At 40k and
    250k documents, every top-100 id and score matched exactly. Impact versus
    materialized mean/p50/p95/p99/QPS ratios were
    `0.976/0.978/0.973/0.980/1.024` and
    `0.977/0.968/1.007/0.991/1.023`; every blocking gate passed.

Acceptance: writes immediately invalidate only stale specialization; the
neutral/fragmented path remains correct. A quiescent index returns to the
baseline contiguous scorer for the warmed benchmark working set and passes the
no-regression matrix without a mandatory whole-corpus fold.

### CSG-8: Eventual Semantic Completion

- [x] Store semantic-pending identities in the same L0 segment lifecycle.
  - L0 record v3 now has checksummed `SEMANTIC_COMPLETE` and
    `SEMANTIC_QUARANTINE` forms. Completion values are sorted positive
    semantic impacts; both forms bind one prior document slot to an exact
    input fingerprint. The native lexical-first lifecycle smoke proves the
    pending identity remains query-visible through INSERT and indexed UPDATE.
- [x] Append exact completion/quarantine/retirement records as segment data.
  - Manifest v7 and payload v3 now persist exact semantic transition counts
    and fixed-width completion/quarantine state. A semantic-only segment can
    reference an older global slot through a sparse map, and bounded
    compaction unions maps and retains the latest transition without
    duplicating the document-version owner.
  - The native worker now appends bounded completion/quarantine batches to
    linked L0. Query overlay consumes the exact transition, and pending seal
    publishes semantic-only or mixed immutable payloads without duplicating
    the document-version owner. Fresh v3 publication, worker completion,
    UPDATE, DELETE/VACUUM retirement, seal, and cold restart pass through the
    public native route.
- [x] Reject stale completion after update/delete while accepting a valid HOT
  successor whose indexed input fingerprint is unchanged.
  - Model output is staged before publication, then revalidated through
    PostgreSQL's visible tuple chain and the exact input fingerprint. A changed
    indexed version receives an empty terminal transition; an unchanged HOT
    successor retains the completion without emitting a new L0 UPSERT.
- [x] Recover semantic debt after an uncommitted completion append crashes.
  - A real-model gate stops PostgreSQL immediately after the completion record
    is appended but before commit. Recovery ignores that aborted transition,
    retains the original sealed debt, and a normal retry converges to the same
    semantic score with zero pending work.
- [ ] Prioritize query inference, then completion, then ordinary large physical
  maintenance. Pending-L0 hard pressure, free-page safety, and hard fanout may
  preempt completion so model throughput cannot block lexical availability.
  Prove that semantic and I/O lanes may overlap only under independent
  headroom while root publication remains serialized.
- [ ] Compact semantic records without re-encoding unchanged documents.

Acceptance: lexical visibility is immediate, foreground inference is zero,
completion converges fairly, and all current eventual lifecycle gates pass.

### CSG-9: Recovery, Replication, Memory, And Concurrency

- [ ] Test crash before/during/after manifest publication.
- [ ] Test concurrent readers, writers, compaction, fold, VACUUM, REINDEX, and
  DROP.
- [ ] Test savepoints, 2PC, old snapshots, standby replay, promotion, and
  restart.
- [ ] Prove shared-memory and backend-local RSS remain bounded.
- [ ] Prove one hot index cannot starve another index or query inference.

Acceptance: no ambiguous manifest, stale posting, lost work, unbounded memory,
or fairness failure.

### CSG-10: Product Closure

- [ ] Run BM25 and SAE CRUD/lifecycle suites.
- [ ] Run exact fragmented/full-rebuild differential tests.
- [ ] Run static and dynamic core performance matrices.
- [ ] Run package/install/upgrade and clean-cluster tests.
- [ ] Update architecture, parameters, operations, migration, testing,
  release-readiness, API, and changelog documentation.
- [ ] Remove replaced delta/replacement-generation code and obsolete tests only
  after equivalent gates pass.
- [ ] Clear every issue below and perform a final line-level review.

Acceptance: all completion rules at the top of this document pass.

## Open Issues

| ID | Severity | Issue | Required resolution | State |
| --- | --- | --- | --- | --- |
| CSG-I1 | P0 | Current lexical postings materialize IDF/average-length-dependent impacts, so a statistics change logically stales every unchanged posting. | Statistics-neutral lexical facts and the exact dynamic scorer now preserve rows and scores across statistics changes. Optional epoch-bound impacts are never correctness authority. | Resolved |
| CSG-I2 | P0 | Current lightweight fold publishes one replacement generation and still rewrites the complete base. | Linked L0, bounded pending seal, selective segment compaction, and term-local COW folds converge without rewriting the complete base. The 32-rotation gate proves sustained bounded convergence. | Resolved |
| CSG-I3 | P0 | A segment design can double-score old and replacement tuple versions without a stable document-version invariant. | Immutable version slots, document COW ownership, frozen retirements, aborted holes, and one mixed read view pass CRUD/MVCC/restart qualification. | Resolved |
| CSG-I4 | P0 | Workload fold or explicit full fold can create gaps/duplicates if its coverage watermark is not atomic with the manifest. | Coverage is restricted to complete immutable extent boundaries and published in the same descendant COW manifest as its fold reference. Major/minor/tail and restart gates prove exact exclusion. | Resolved |
| CSG-I5 | P1 | Fragment chains may exceed the latency bound under sustained writes. | Eight-extent hard pressure triggers bounded compaction or mandatory term-local fold; 32 rotations and non-uniform high-DF pressure converge within the declared segment/byte limits. | Resolved |
| CSG-I6 | P1 | Old snapshots may require retired segments after a new manifest is published. | Both trailing truncation and interior reuse conditionally acquire relation `AccessExclusiveLock`, drain old-root readers, and revalidate the current root and relation size. A busy fence makes maintenance yield or append rather than wait. Native old-reader, reuse, and crash-restart gates pass. | Resolved |
| CSG-I7 | P1 | Impact specialization can publish against a stale statistics epoch or remain selected after an unsealed lexical L0 changes live BM25 statistics. | Publication now revalidates the exact manifest and both linked-L0 frontiers. Selection requires complete effective major/minor coverage, matching statistics epoch, and empty active/pending L0. Any mismatch immediately uses the exact neutral fallback; native INSERT, seal, fold, promotion, cache-clear, and crash-restart gates pass. | Resolved |
| CSG-I8 | P1 | Segment/term directory metadata can grow with mutation count. | Segment count and per-term extents are hard-bounded; COW term leaves update only changed paths, while geometric compaction and folds prevent mutation-count growth. | Resolved |
| CSG-I9 | P1 | Existing cache and generation identities assume one base plus one delta extent. | Runtime and shared-cache identity now bind the checked read root, manifest, linked-L0 frontiers, storage version, and contract rather than legacy base/delta ranges. | Resolved |
| CSG-I10 | P1 | Full convergence may be exact but slower than the frozen baseline. | A strictly eligible lexical-impact read image now uses the materialized sparse hot loop over the same COW authority. Neutral, semantic, mixed, weighted, stale, and active-L0 shapes fall back to the exact global scorer. Paired 40k and 250k matrices match every id/score and meet all latency/QPS gates; the 44-gate lifecycle covers retirement, invalidation, rebuild, cache clear, and restart. | Resolved |
| CSG-I11 | P0 | The first term-directory draft did not distinguish lexical-neutral facts from semantic or epoch-specialized direct impacts, which would force split query paths. | Add checksummed extent scoring kinds and a single mixed scorer/read view. | Resolved |
| CSG-I12 | P0 | The first manifest draft equated live BM25 document count with stable score-workspace slots, so a retired version would require global renumbering or reject a valid read view. | Separate `visible_document_count` and monotonic `document_slot_count`; add append-only version records next. | Resolved |
| CSG-I13 | P0 | Reusing a logical-document slot across UPDATE would make old and replacement postings accumulate before snapshot-aware retirement. | Allocate one immutable slot per heap tuple version; UPDATE appends a replacement slot and retires the prior slot. | Resolved |
| CSG-I14 | P1 | The first canonical four-byte value scorer selected TF/impact storage inside every posting iteration and exceeded the local eight-extent latency target. | Hoist value-source and document-map selection to the extent boundary, leaving branch-free posting loops. | Resolved |
| CSG-I15 | P0 | Independent valid checksums did not prove that a directory term actually referenced the matching payload run, allowing a term/kind permutation to preserve byte coverage. | At attach, match every directory extent to the next canonical run by term, kind, offset, and count. | Resolved |
| CSG-I16 | P0 | A crash or failed COW build before manifest publication leaves unreachable object pages. Concurrent active-L0 appends can interleave those objects, so they are not necessarily a truncatable tail. | Walk the complete checked root closure; truncate only the revalidated unpublished suffix; and build an in-memory best-fit allocator from the exact interior complement only after the old-reader fence. Reused pages receive Generic WAL full-page images. Failed publication leaves unreachable pages for the next derived inventory, without a persistent free-list. | Resolved |
| CSG-I17 | P0 | Listing a mutable active L0 descriptor inside the immutable manifest would require rewriting the manifest for every foreground append. | Keep sealed segments in the immutable manifest; atomically snapshot the active linked-L0 identity/frontier beside the manifest reference in the metapage read root. | Resolved |
| CSG-I18 | P0 | Removing the legacy serialized index would also remove BM25 parameters and the text vocabulary needed to compile queries. | Store a checksummed manifest-owned query contract containing only global scorer and vocabulary metadata, never duplicate postings. | Resolved |
| CSG-I19 | P0 | Rebuilding only params and corpus statistics could silently score a posting against a zero document length when its tuple-version metadata was missing. | Reconstruct slot lengths from unique immutable version records at attach time and reject every posting whose global slot has no version owner. | Resolved |
| CSG-I20 | P0 | Term-directory serialization originally required its final manifest object ref, but that ref exists only after serialization and native page append. | Separate logical directory validation used during build/serialization from full published-manifest validation used at attach. | Resolved |
| CSG-I21 | P0 | A v3 metapage intentionally clears the legacy generation signature, so accepting its checked physical root alone would not detect changed BM25/tokenization reloptions. | Persist the current generation-contract digest in the immutable manifest and validate it against runtime options on every cache acquisition. | Resolved |
| CSG-I22 | P0 | Publishing v3 by default before linked-L0 CRUD exists would let foreground writes fall back into the incompatible v2 delta format. | Keep the first native v3 build behind a superuser-only test switch and fail v3 mutation paths closed until CSG-4 replaces the switch with linked-L0 append. | Open |
| CSG-I23 | P0 | The first page writer conflated the payload's embedded zero-range checksum with the page envelope's complete-object checksum, so a valid canonical payload could not be published. | Keep the embedded codec checksum for payload corruption and store the complete blob checksum in the descriptor/object ref used by page closure validation. | Resolved |
| CSG-I24 | P0 | The first query-capable v3 generation was reported as invalid because generation status, signature, and logical byte accounting only interpreted v2 physical fields. | Load only the checked immutable manifest for control-plane reporting and expose v3 storage, contract, segments, L0 frontiers, and bytes through the existing status API. | Resolved |
| CSG-I25 | P0 | An empty v3 index had no term-array allocation, but the mixed scorer required a non-null term pointer before applying its existing zero-document fast return. | Require term extents only for a nonempty vocabulary and cover the empty mixed scorer plus native empty-index query path. | Resolved |
| CSG-I26 | P1 | Reporting the manifest start plus the relation high-water mark as one legacy primary range implied that fragmented immutable objects and future retired pages were contiguous live storage. | Keep legacy contiguous range fields zero for v3 and report fragmentation, the exact manifest range, published high-water mark, and logical manifest-owned bytes separately. | Resolved |
| CSG-I27 | P0 | The linked-L0 page/frontier draft had no stable mutation-record contract. Reusing the v2 raw-value delta would defer tokenization to reads, reject terms absent from the immutable vocabulary, and retain a one-page row-size limit. | Store portable checksummed logical records with numeric or normalized UTF-8 atoms, frame them independently across pages, and reserve sequence plus document slot in the read root. | Resolved |
| CSG-I28 | P0 | Requiring active-L0 page count to be no greater than logical record count rejects every valid record that spans multiple physical pages. | Bound pages and records independently; traversal must prove fragment and logical-record cardinality against the published frontier. | Resolved |
| CSG-I29 | P0 | Linking fragments as they are written can expose a partial logical record after an error or crash. | Publish a complete-fit tail append with the root in one WAL record; otherwise write a complete unreachable chain first and atomically publish only its old-tail link plus the advanced root. | Resolved |
| CSG-I30 | P0 | A corrupt frontier could advertise an unbounded logical record count before page traversal and force a large cache allocation. | Bound each frontier to 131,072 logical records, bound total attach allocation, and prove exact contiguous sequence cardinality before accepting the root. | Resolved |
| CSG-I31 | P0 | A slot-only RETIRE record can hide an old TID, but leaving its contribution in BM25 `N`, average length, and per-term DF changes every live score. | Keep live `N` and length in L0 replay; intersect the bounded sorted retirement set with each queried lexical extent to subtract dead DF, then clear retired scores. | Resolved |
| CSG-I32 | P0 | The first v3 VACUUM retirement path cold-loaded complete sealed payload objects to reconstruct the TID-to-slot map, while convergent semantic completion needed a bounded durable pending frontier. Both defects came from keeping document metadata inside posting payloads. | Manifest v9 provides the authoritative document/version COW directory and semantic maintenance consumes its bounded actionable summaries. VACUUM now visits checked document COW leaves plus bounded linked-L0 records, excludes existing retirements, and opens no sealed posting payload. Native CRUD, repeat-VACUUM, compaction, restart, and score parity pass all 44 gates. | Resolved |
| CSG-I33 | P0 | Treating a complete neutral fold as normal convergence would reintroduce whole-index maintenance and contradict the product goal. | Converge only the bounded hot working set; reserve complete fold for explicit REINDEX, migration, or qualification. | Resolved |
| CSG-I34 | P1 | A heat-only fold policy can waste I/O on large cheap-to-scan terms or churn under updates. | The first gate requires root-stable heat and repays exact surface reduction against input bytes before one bounded fold. Query-associated block work is recorded. Exact per-term page-transition/pruning slack, hysteresis, and per-index/database rewrite budgets remain required before final policy qualification. | In progress |
| CSG-I35 | P0 | The periodic-collation literature pauses ingestion while rewriting block order, which is not acceptable for PostgreSQL foreground writes. | Active-to-pending rotation is O(1); every seal, compaction, and term fold is built outside the append lock and publishes only after a short root revalidation while the new active L0 continues accepting writes. | Resolved |
| CSG-I36 | P0 | A second active-L0 threshold can be reached while the prior pending L0 is still unsealed. The current writer treats the rotation threshold as the hard limit and rejects the first append at that soft boundary. | Soft rotation now occurs at half the hard record/page frontier. If pending is occupied, foreground appends continue into the reserved half, emit an urgent maintenance hint, and reject only at the hard bound. Native v2/v3 parity covers one pending frontier plus three active records and complete bounded convergence. | Resolved |
| CSG-I37 | P0 | Payload ownership was inferred from the current manifest, so a descendant manifest could not reuse an unchanged ancestor payload and every seal would silently become a full payload rewrite. | Persist `payload_owner_manifest_id` in each checksummed descriptor and validate the exact ancestor-owned object reference without transferring ownership. | Resolved |
| CSG-I38 | P0 | Rebuilding the complete global term directory from all segment payload views would make every seal read all historical posting bytes even after payload ownership became copy-on-write. | Validate the unchanged descriptor prefix, copy prior directory extents, and append only the new segment's ordered runs; compare against the full logical rebuild oracle. | Resolved |
| CSG-I39 | P0 | Rollback and savepoint rollback consume monotonic document slots; dropping those L0 records would leave an unrepresentable gap, while slot reuse would violate tuple-version identity. | Persist strict frozen aborted-hole records with no TID, length, fingerprint, semantic state, or postings; preserve the zero workspace slot and reject every posting reference to it. | Resolved |
| CSG-I40 | P0 | Freezing committed/aborted L0 transaction state or folding retirements before the oldest relevant PostgreSQL snapshot can change visibility for an already-running reader. | Block sealing on unresolved/prepared transactions and retain transaction identity until PostgreSQL's safe non-removable horizon proves the immutable outcome globally observable. | Resolved |
| CSG-I41 | P0 | Sealing a pending RETIRE into an immutable payload without replaying immutable retirement metadata would make its old tuple version searchable again after the L0 frontier is cleared. | Collect only frozen payload retirements into the same sorted read-side set as L0 retirements, reject duplicates/non-frozen records, invalidate TIDs, and verify manifest live statistics without reopening posting runs. | Resolved |
| CSG-I42 | P0 | Query contracts were owned only by the current manifest, forcing every pending seal to rewrite the complete vocabulary even when no query metadata changed. | Permit exact ancestor-owned query-contract references, bind the serialized owner identity during decode, and require current vocabulary compatibility. | Resolved |
| CSG-I43 | P0 | A seal that rebuilt the read root ad hoc could clear or roll back the active frontier written after rotation, even when all new objects were valid. | Centralize the root transition: require the exact monotonic manifest identity, preserve active byte-for-byte, clear only pending, and advance one append-only high-water mark. | Resolved |
| CSG-I44 | P0 | Requiring a new manifest page to begin after the latest root high-water mark would make any concurrent active-L0 append invalidate the worker build or force foreground writes to block for the full seal. | Permit physical page interleaving; publish by unique manifest identity, exact checked object closure, preserved active frontier, and a nondecreasing relation high-water mark. | Resolved |
| CSG-I45 | P0 | A seal writer that reused ancestor ownership but still serialized every payload would preserve format correctness while retaining whole-index write amplification. | Validate an exact descriptor prefix, write only the new pending payload, derive the replacement directory from prior metadata plus its runs, and reuse the query contract unless vocabulary metadata changed. | Resolved |
| CSG-I46 | P0 | A slot-only pending RETIRE did not carry the old document length, so a seal could not update global live-length statistics without reopening an ancestor payload or trusting a stale aggregate. | Store the exact retired version length in L0 record v2, validate it during mixed replay, and feed it from VACUUM's checked document-version snapshot. | Resolved |
| CSG-I47 | P0 | Manifest validation bounded raw posting DF by live document count even though query replay subtracts retirements later, so a legal retirement of a high-DF document could make an immutable manifest fail validation. | Bound raw DF by monotonic document slots, subtract checked retired posting membership at read time, and reject any corrected live DF above visible `N`. | Resolved |
| CSG-I48 | P0 | Immutable retirement payloads dropped the exact retired document length carried by L0, so later selective compaction could not reconstruct live-length changes from the selected segments alone. | Persist length in the fixed-width retirement record, validate all reserved bytes, and bump the rebuild-only segment payload format to v2. | Resolved |
| CSG-I49 | P0 | Rotation creates an immutable pending L0, but no worker path yet classifies its XIDs at PostgreSQL's safe horizon, compiles one descendant segment, and atomically clears only that exact pending frontier. A second rotation therefore reaches bounded foreground backpressure. | Build unreachable COW objects from a pending-only snapshot, defer the complete seal on unsafe transaction state, then compare the latest root under the short append lock and publish only if its ancestor and pending identities still match. Preserve concurrent active L0 byte-for-byte. | Resolved |
| CSG-I50 | P0 | A selective merge that rebuilds the complete directory or normalizes posting values would turn physical maintenance into a semantic rewrite and reopen every historical payload. | Merge only one contiguous selected range, preserve every MVCC and posting value byte, reuse unselected descriptors, and replace only selected directory extents. | Resolved |
| CSG-I51 | P0 | Reusing the pending-seal root transition for compaction would clear an unrelated immutable pending frontier, while a full-snapshot writer would reopen every payload. | Add a range-only loader, COW replacement writer, and physical-only root transition that preserves both linked L0 frontiers exactly. | Resolved |
| CSG-I52 | P0 | Pending-seal admission checked each new run independently, so two new extent kinds for one term could pass at old count seven and fail only after unreachable page writes began. | Aggregate new runs per term before COW, trigger compaction at six extents, and keep each compaction pass bounded to eight segments and 64 MiB. | Resolved |
| CSG-I53 | P1 | One hand-built four-segment merge did not prove that repeated foreground rotations converge instead of accumulating immutable fragments or rewriting the largest segment for each update. | Drive 32 one-record rotations through the native worker, require every compaction to stay within the segment/byte budget, compare every result to a v2 oracle, and restart at the converged root. | Resolved |
| CSG-I54 | P1 | `ii42_index_details` and raw generation-cache diagnostics still read legacy metapage debt counters. A linked-L0 index can therefore report zero pending writes and only sealed documents while `generation.delta` correctly reports an active record. | For convergent storage, report linked-frontier records/bytes directly, label documents as sealed-generation scope, and count exact upsert/retire debt from bounded linked-L0 record headers without reading historical posting payloads. | Resolved |
| CSG-I55 | P0 | Geometric tier tests did not prove that six hot-term extents with unlike payload sizes can converge before the hard eight-extent limit. | Build six native segments across multiple size classes, require the selector to choose only the smallest bounded contiguous range for `extent_pressure`, and compare query/restart state to v2. | Resolved |
| CSG-I56 | P0 | Optional workload fold can consume the same worker, I/O, and cache capacity needed by semantic completion, pending seal, or hard-fanout compaction, creating freshness debt or foreground p99 spikes. | Split mandatory structural convergence from optional workload convergence. Keep lexical frontier safety first, semantic completion ahead of large immutable maintenance, and mandatory boundedness ahead of optional fold. Give every class a bounded round budget; permit fold only under measured headroom and make it preemptible. Resource-separated inference and I/O may overlap, but root publication stays serialized. | Open |
| CSG-I57 | P0 | Waiting for semantic inference before sealing lexical pending L0 couples foreground write capacity to model throughput. Mutating or duplicating an old document-version owner would instead violate immutable COW ownership. A single chronological completion cursor is also insufficient because one future-dated quarantine would block unrelated work. | Convergent eventual-SAE UPSERT records the exact input fingerprint and pending seal publishes committed lexical versions as semantic-pending without waiting for inference. The bounded actionable worker appends completion/quarantine transitions; query overlay and semantic-only/mixed seal consume them through the same document COW authority. Realtime convergent-SAE writes fail closed. Fresh v3 CRUD, completion, retirement seal, restart, post-inference stale/HOT revalidation, and post-append crash retry now pass. Remaining work: migration and broader concurrency. | Open |
| CSG-I58 | P0 | The current COW append avoids reading old posting payloads but still allocates and serializes the complete flat `term_offsets + extents` directory on every seal, making metadata publication `O(vocabulary + extents)`. | Add CSG-3B paged COW directory leaves keyed by stable term id; rewrite only changed leaves/root paths and retain the flat form as an oracle or derived accelerator. | Resolved |
| CSG-I59 | P0 | Extending the current query contract with one unseen lexical term rewrites all prior vocabulary strings, so new-term admission is not bounded by the changed row. | Split stable scorer/model contract from append-only immutable lexical ranges referenced by COW term records. Prove stable contract identity, exact new-term lookup, restart, and compaction preservation through the native lifecycle smoke. | Resolved |
| CSG-I60 | P0 | One manifest-wide neutral-fold object and coverage sequence cannot represent independent hot-term working-set folds or safely advance one term without rewriting unrelated terms. | Store term-local fold references and coverage in COW directory leaves; batch selected runs in immutable fold bundles while preserving one logical directory. Term-local refs, publication, reads, and bounded-tail advancement pass; multi-term worker batching remains open. | Open |
| CSG-I61 | P0 | The publication description invalidated all optional folds after every append, contradicting the exact prefix-plus-tail model and preventing convergence under sustained low-rate writes. | Descendant COW term records retain neutral major/minor refs and coverage while later events append to the exact tail. Contract changes invalidate authority; statistics changes make only epoch-specialized impacts ineligible. | Resolved |
| CSG-I62 | P0 | The current manifest serializes one raw document-frequency value per vocabulary term, so every seal remains `O(vocabulary)` even after posting and directory publication become COW. | Move exact raw DF into the corresponding COW term leaf; keep only corpus-wide scalar BM25 facts and the statistics epoch in the manifest. | Resolved |
| CSG-I63 | P1 | Treating a persistent fold and shared-cache residency as one object would either make correctness depend on volatile memory or expose a cold-cache latency cliff after publication. | The checksummed fold remains manifest-reachable authority, and publication now reads and validates the complete new object before the optional COW switch, warming its pages without making residency authoritative. Remaining: bounded restart preload from persistent hot-fold descriptors and an explicit cache-eviction latency/correctness gate. | In progress |
| CSG-I64 | P0 | Persisting only logical COW object ids would require a second global id-to-page map after restart; predicting one contiguous allocation would conflict with concurrent L0 appends. | Embed complete immutable page-chain refs in parent nodes and write changed objects bottom-up. The core fake store and real PG18 relation/restart gates pass without a second locator map. Publication closure is tracked separately by CSG-I65. | Resolved |
| CSG-I65 | P0 | Manifest v7 treats the term directory as one flat object whose object id and owner both equal the current manifest. A COW root has its own object identity and may retain recursively reachable ancestor-owned children, so relaxing the old check would make closure and reclamation ambiguous. | Manifest v8/v9 provide complete recursive term/document refs. One validating visitor and exact physical-range inventory now cover recursive objects, embedded fold/catalog refs, immutable payloads, and linked L0 pages without a second locator catalog. Native duplicate-ref, interior-debt, tail-cleanup, old-reader, and restart gates pass. | Resolved |
| CSG-I66 | P0 | The in-memory COW builder assumes one dense local object-id array and numeric child-before-parent ordering. A restarted descendant must path-copy from externally stored ancestor nodes without loading the complete tree or comparing unrelated owner-local ids. | Make object identity the pair `(owner_manifest_id, object_id)`, allocate new ids only within the descendant owner, validate descent by radix level/prefix/full ref/checksum, and implement an external path-copy update that reads and rewrites only touched leaves and root paths. | Resolved |
| CSG-I67 | P0 | Publishing a term-local fold by removing or rewriting its source segment descriptors would either hide unrelated cold terms or make hot-fold publication a segment-wide rewrite. | Keep fold objects standalone. Update only selected COW term leaves, exclude covered source events by the term-local sequence watermark, and include every retained standalone fold/catalog object in the exact recursive reachability inventory. Native fold, compaction, inventory, restart, and exact-score gates pass; reader-fenced physical reuse is provided by CSG-I6/I16. | Resolved |
| CSG-I68 | P1 | Bounded extents alone do not recover dynamic-pruning efficiency when each fragment has a loose term-wide upper bound. | Canonical global-slot block records, one global mixed pruning schedule, COW document-length summaries, active-L0 bounds, exact fallback, and native parity now pass. Bounded query-associated pruning counters are exposed and feed workload observations. Exact per-term slack/page transitions, admission use, and performance qualification remain open. | In progress |
| CSG-I69 | P1 | Treating quiescent convergence as all-query static equivalence would silently require a whole-corpus fold. | Guarantee mathematical equivalence for every key, static-performance equivalence for the observed hot working set, and an explicit bounded first-hit penalty plus asynchronous fold admission for unseen cold keys. | Resolved |
| CSG-I70 | P0 | A pressured term can span large, unlike segments whose smallest legal whole-segment range exceeds the per-action byte/segment budget. Selecting only another whole-segment merge cannot guarantee the hard extent bound. | Prefer bounded whole-segment compaction, then fall back to a mandatory term-local structural fold that updates only the pressured COW leaf and exact coverage watermark. Keep the source segments for unrelated terms until normal reachability reclamation. Native worker and restart gates pass with hard action limits of eight segments and 64 MiB. | Resolved |
| CSG-I71 | P1 | Catalog publication was bounded, but pending seal still cloned complete scoring metadata, rebuilt the complete text-to-id map, and then recursively inventoried all current pages before publishing a fixed changed-term batch. | Sparse compilation now sorts only changed postings; manifest v10 owns a restart-safe COW lexical lookup; seal resolves only unique changed terms; and mandatory publication is append-only rather than paying for optional reclamation. Fixed two-term medians changed from 9.2/86.7/452.9 ms originally and 5.93/64.81/272.93 ms after lookup-only cutover to 1.29/1.51/1.93 ms at 2k/20k/100k vocabulary. Native 45/45 and real-model SAE 11/11 gates pass. WAL/byte and qualification-host measurements remain release work, not this structural defect. | Resolved |
| CSG-I72 | P0 | A term fold whose watermark cuts through a later compacted extent cannot exclude covered postings without per-posting sequence metadata, causing duplicate or missing scores. | Publish coverage only at whole-extent boundaries. COW replacement keeps fully covered runs hidden and replaces wholly post-coverage runs normally. A touched-leaf preflight now detects straddling before merge/page writes; the native worker selects a legal bounded subrange or explicitly defers, and restart parity passes. | Resolved |
| CSG-I73 | P0 | At hard manifest/extent pressure, every bounded compaction subrange may conflict with one or more inherited fold watermarks. Correctly deferring avoids corruption but can repeatedly select the same impossible action and stop convergence. | Return the first conflict term and fold-forward that exact term to the selected compaction's complete end boundary under the same eight-segment/64-MiB budget, then retry compaction in a later worker round. The worker does not requeue a blocked lexical-impact or over-budget fold, and reports the exact blocker instead of spinning. | Resolved |
| CSG-I74 | P1 | Raw segment or extent count is an incomplete proxy for read cost: colocated blocks can approach contiguous performance while a small number of distant objects can still cause cache misses and loose-bound work. A count-only policy can therefore over-fold cheap keys and ignore expensive ones. | Extent count remains the hard fanout invariant. Optional work now combines bounded decayed posting-key heat, candidate work, input/posting bytes, surface reduction, and geometric rewrite gates. Remaining: exact per-term page-transition/pruning-slack accounting, explicit rewrite/storage budgets, and warm/cold hotspot-shift qualification. Persistent folds remain valid if heat telemetry is lost. | In progress |
| CSG-I75 | P0 | Segment-local block ordinals or a non-monotonic document map make fold and tail bounds incomparable, so a query could underestimate a mixed block or require one heap per segment. | One global-slot block scheduler now sums signed lexical-neutral, lexical-impact, and semantic-impact bounds across fold, immutable tail, and linked L0, then maintains one exact heap. Core exact-score comparisons and native BM25/SAE lifecycle gates cover retirements, semantic transitions, compaction, fold-forward, restart, and visibility catch-up. | Resolved |
| CSG-I76 | P1 | Duplicating document-length extrema in every lexical term block would multiply metadata and force unrelated posting rewrites after a document change. Omitting them would make neutral-BM25 block bounds too loose or unsafe. | Document COW v2 stores conservative count/min/max summaries in the existing authoritative tree. Bulk checked traversal materializes contract-aligned block extrema once per sealed snapshot, while active/pending L0 adds transient extrema and block records. Missing optional metadata selects exact scoring; malformed checked metadata fails closed. | Resolved |
| CSG-I77 | P0 | Updating one shared heat table under the generation-cache LWLock for every queried posting key would serialize hot concurrent reads and turn an optional optimization into a foreground regression. | The backend retains at most 64 keys, drops excess observations, and flushes only after 32 successful segmented queries. One short lock merges into a fixed four-way 4,096-entry table; work hints are emitted after release. Unit tests cover decay, root stability, cooldown, and bounded eviction. Native 70-key replay proves no mid-query/full-table flush and exactly one batch flush. Cross-backend throughput qualification remains open. | In progress |
| CSG-I78 | P0 | Query heat emits a maintenance hint, but the convergent candidate scan currently declares work due only for active/pending L0 or unpublished tail pages. A workload-only hint can therefore be cleared without attempting its eligible persistent fold. | The candidate scan now admits one root-stable heat-table candidate as optional debt without a vocabulary scan. A native background wakeup published the eligible COW fold with no active/pending L0 and exact v2/v3 rows and scores. | Resolved |
| CSG-I79 | P0 | The maintenance candidate records semantic, publication, fold, and debt fields, but the comparator currently ignores all of them after urgency/staleness. Optional work on one index can run before overdue semantic completion on another, contradicting the documented worker order. | The native classifier now assigns query-visibility, semantic-completion, structural, and optional action classes. Urgent/stale state precedes class; the existing database-local fairness cursor applies within each class. One worker transaction still publishes at most one bounded action. | Resolved |
| CSG-I80 | P0 | The convergent candidate path returns after checking linked-L0 and unpublished-tail debt. Once lexical sealing clears both frontiers, semantic-pending documents that remain in the authoritative document COW tree can lose their maintenance hint and never reach asynchronous inference. | Candidate classification now performs one bounded actionable-document lookup through document COW subtree summaries. A real-model background wakeup rediscovered and completed sealed semantic debt after both L0 frontiers had cleared. | Resolved |
| CSG-I81 | P0 | Creating an empty convergent `int4[]` index can retain the synthetic empty-token vocabulary while the core empty index legitimately omits exact DF arrays. Segment publication copied `doc_frequencies` unconditionally whenever `vocab_size > 0`, causing a backend SIGSEGV. | Convergent publication now materializes the empty index's mathematical all-zero DF vector and copies exact source DFs only when present. Empty numeric creation, subsequent L0 writes, exact parity, convergence, and restart pass. | Resolved |
| CSG-I82 | P0 | Public `ii42_index_maintain_due(...)` independently reimplements the legacy v2 scheduler in PL/pgSQL. It can miss convergent semantic COW debt and heat-only folds, and can order work differently from the built-in worker. | The SQL surface is now a C materialized SRF. Catalog enumeration supplies automatic-policy OIDs, while public and worker routes share the exact candidate classifier, comparator, non-blocking executor, fairness cursor, and result accounting. Native replay proves mandatory structural work precedes optional heat and that the public route later discovers and publishes the queued heat-only fold. | Resolved |
| CSG-I83 | P0 | Physical standby WAL replay can replace an `auto_preload` generation without emitting a foreground work hint. The preload worker then waits for the five-minute catalog-reconcile interval while the obsolete resident remains hot and the current generation stays cold. | Recovery-mode preload reconciliation now polls only `auto_preload` catalog metadata at the greater of five seconds and the configured preload interval. Standby replay retired the old resident and loaded the replacement generation in about seven seconds while every durable maintenance surface remained a recovery no-op. | Resolved |
| CSG-I84 | P0 | The superuser-only full-overlay oracle gate is evaluated only after opening the semantic payload. A malformed or absent payload can therefore mask the required `insufficient_privilege` rejection for an unprivileged application role. | The privilege gate now runs after source-table/RLS authorization but before semantic payload I/O or result allocation. The complete runtime-service privilege smoke passes for an ordinary application role. | Resolved |
| CSG-I85 | P0 | The low-memory SAE builder conflates retaining a streamable primary index with selecting convergent-segment output. It discards the legacy semantic payload whenever a segment source exists, even if publication still selects v2, so `CREATE INDEX ... WITH (sae=true)` can succeed with a BM25-only physical generation that fails its declared contract. | Streaming retention and convergent output are now independent. Legacy v2 publishes its complete unified semantic payload without a duplicate primary matrix; v3 consumes the checked segment source. The runtime privilege smoke and all eight real-model convergent lifecycle gates pass. | Resolved |
| CSG-I86 | P0 | Advancing one high-DF term copied its complete prior neutral fold plus a small selected tail. Repeated low-rate updates were exact but could create unbounded write amplification and cache churn, contradicting the sustained-update product goal. | COW term-map v6 and the worker preserve independently referenced major/minor coverage plus raw tail. Optional carry requires comparable new posting bytes; ratio/structural/quiet-hot promotion is explicit; publication validates and prewarms the new object. A 38-gate native lifecycle run proves small-tail deferral, geometric carry, zero-extent promotion, exact scores, restart, and 32-rotation convergence. The v2 paired matrix makes converged-vs-static performance a blocking gate. Broader mixed CRUD latency and qualification-host scale remain under CSG-10 rather than this format defect. | Resolved |
| CSG-I87 | P1 | An abnormal temporary PostgreSQL backend could leave the lifecycle smoke blocked indefinitely in `pg_ctl -m fast`, while a pre-existing output JSON remained on disk and could be mistaken for fresh passing evidence. | Remove the requested artifact before execution, bound fast shutdown to 30 seconds, and escalate failed cleanup to immediate shutdown. A failed run can no longer retain a stale green report or orphan the isolated test cluster indefinitely. | Resolved |
| CSG-I88 | P1 | Optional compaction and fold still derived an exact whole-root reachability complement before interior reuse. Fixed 1,664-byte compaction measured 5.74/63.83/285.88 ms at 2k/20k/100k vocabulary, proving global metadata cost independent of rewritten input. | Manifest v11 now authenticates at most 64 canonical retired ranges. Routine optional work consumes only these ranges after the nonblocking reader fence and root/high-water revalidation; the new manifest is append-only and full reachability remains diagnostics/scrub only. Fixed-input medians are now 1.27/1.27/1.56 ms, all result rows remain exact, native lifecycle passes 46/46, and real-model SAE lifecycle passes 11/11. | Resolved |
| CSG-I89 | P1 | The first bounded retirement producer records prior manifests and explicitly replaced segment payloads, but successful COW path-copy and pending-L0 consumption can also supersede internal COW objects or linked L0 pages. They remain safe unreachable debt, yet high churn may require an explicit scrub before relation bytes plateau. | External term/document/lexicon patches now return every old object ref they supersede, and pending seal returns every consumed linked-L0 page. The native no-failure gate reports exact hint/interior equality at both its first transition (`14/14`) and final reuse state (`118/118`); fixed-live-set UPDATE/VACUUM remains v2-query exact with complete transition evidence. | Resolved |
| CSG-I90 | P0 | Exact retirement evidence alone does not bound relation growth. In a 24-cycle, four-row UPDATE/VACUUM matrix, every cycle remained TID/score exact and final hints covered all `591` unreachable blocks in only four ranges, but the published high-water mark grew from 40 to 608 blocks because foreground L0 and mandatory seal still append. | Reader-fenced optional publication now removes handed-off ranges from the descendant manifest, WAL-marks them recyclable, and exposes them to PostgreSQL's reconstructible index FSM. Every claim verifies the physical marker and otherwise leaks safely/falls back to append. Old-reader tests force zero reuse before release and positive reuse afterward; restart and exact query gates pass. The 48-cycle high-water mark fell from `608` to `79`; the remaining three-block cadence is document-slot capacity owned by CSG-I92, not page reuse. | Resolved |
| CSG-I91 | P0 | The first 48-cycle FSM-reuse run reduced fixed-live-set growth from `40 -> 608` blocks to `40 -> 79`, but did not reach a true plateau. Every second tier compaction copied the prior historical segment unchanged: selected input grew from `1,960` to `6,476` bytes while only four rows remained live. Recyclable pages therefore work, but live segment payloads still retain VACUUM-safe retired postings and version records forever. | Query attachment now obtains tuple-version/TID/length/retirement authority from one COW document traversal; immutable payloads own postings only. Bounded selected compaction drops every event for COW-authoritative frozen retirements and emits a checked empty history barrier when nothing remains. Alternating inputs stay near `1,248 / 1,888-1,976` bytes, full native lifecycle passes 50/50, and delete-all, reinsert, convergence, and restart remain exact. Physical high-water growth is now isolated to CSG-I92 slot capacity. | Resolved |
| CSG-I92 | P0 | CSG-I91 bounded alternating compaction input at about `1,248 / 1,888-1,976` bytes and restored 48/48 native parity, but the fixed four-row relation still grew from 76 to 79 blocks at cycles 16, 31, and 46. The cadence matches one new COW document leaf per 16 monotonic tuple-version slots. Keeping a sparse authority while retaining an ever-growing global score workspace would hide relation growth but still cause unbounded query memory and block scheduling. | Make score-slot identity root-relative rather than permanently unique. A retired slot becomes reusable only after PostgreSQL's removal horizon, every active/pending/immutable posting and semantic reference has been evacuated, and the descendant root records zero current references. Track that bounded residency in document COW metadata, summarize reusable capacity through the existing radix tree, and claim one slot in the same checked root transition that publishes its replacement version. Old roots retain their old incarnation and pages; a current root must never contain postings from two incarnations of one slot. Prove UPDATE/DELETE/INSERT, abort/savepoint, old-reader, restart, standby, and fixed-live-set plateau without a corpus scan or dense workspace growth. | In progress |

## Decision Log

| Date | Decision | Reason |
| --- | --- | --- |
| 2026-07-31 | Supersede permanent score-slot uniqueness with root-relative safe reuse. | CSG-I91 bounded payload history yet fixed-live-set capacity still grew one COW leaf every 16 updates. A descendant root may reuse a numeric slot only after the removal horizon and zero active, pending, immutable, fold, retirement, and semantic references; old roots retain the old incarnation. This preserves snapshot correctness without making query workspace proportional to historical churn. |
| 2026-07-31 | Use a checked recyclable-page marker between manifest retirement and index-FSM reuse. | PostgreSQL's index FSM is reconstructible and may be stale after crash. A physical marker makes stale free hints rejectable, while lost hints cause only safe append fallback or bounded leakage. |
| 2026-07-31 | Reuse the existing relation `AccessExclusiveLock` transition fence as the Hot Standby drain point. | PostgreSQL WAL-logs relation AccessExclusive locks and recovery holds them through transaction completion. Handoff therefore needs no custom WAL resource manager or per-write relation fence when root publication and recyclable markers remain in the same transaction. |
| 2026-07-31 | Reuse interior pages only through a derived, reader-fenced COW arena. | The current manifest remains the sole authority. A nonblocking old-reader fence and root revalidation make its exact unreachable complement safe to overwrite, while append fallback preserves foreground availability and avoids a persistent free-list lifecycle. |
| 2026-07-31 | Keep mandatory pending seal append-only; reclaim interior pages only in compaction/fold or explicit maintenance. | Exact root inventory is optional storage reclamation and scales with global metadata. Coupling it to seal violated changed-set maintenance even though lookup and payload publication were bounded. |
| 2026-07-31 | Persist bounded retirement evidence from COW transitions rather than rediscovering routine garbage from a complete root scan. | Fixed-input compaction scales almost linearly with vocabulary solely because reuse preparation inventories the full current root. Manifest-authenticated hints preserve one storage authority while making normal reclamation proportional to changed objects. |
| 2026-07-30 | Keep workload fold optional; allow the same term-local representation as mandatory structural work. | Quiescent hot paths should recover peak locality, while a hard extent bound still needs a bounded escape hatch when whole-segment compaction is too large. |
| 2026-07-31 | Split an advancing fold into stable major, geometric minor, and bounded raw tail. | FIII-style grouping recovers locality without continuously rewriting the largest list. The current single-fold advance is exact but has the wrong sustained-write amplification; quiet hot keys may still collapse to one prewarmed major without a corpus-wide fold. |
| 2026-07-30 | Keep eventual semantic inference in the worker. | Foreground model inference would make writes unsuitable for dense update workloads. |
| 2026-07-30 | Use one global term directory and one score workspace. | Per-segment top-k would sacrifice the existing II-42 query advantage and complicate exactness. |
| 2026-07-30 | Make the logical global directory physically paged and copy-on-write. | A full flat-directory rewrite on every seal is still corpus-scale metadata work; stable leaves preserve one lookup while making publication proportional to changed terms. |
| 2026-07-30 | Store raw document frequency in term-directory leaves. | Per-term DF changes with touched posting keys; a manifest-wide array would retain hidden `O(vocabulary)` publication cost. |
| 2026-07-30 | Treat active, sealed, neutral-folded, and impact-specialized forms as read shapes of one logical stream. | Immediate visibility and quiescent peak performance can coexist only if every background transition is an exact COW representation change, not a second query path. |
| 2026-07-30 | Never infer missing document semantics during query execution. | Lexical-first visibility is the bounded fallback; document completion belongs to the worker, while only query encoding remains on the online model path. |
| 2026-07-30 | Fold posting keys, not query results. | Term/atom prefixes are reusable across queries, preserve additive scoring, and can be selected from bounded workload heat without creating another result-cache lifecycle. |
| 2026-07-30 | Inherit neutral term folds across ordinary writes. | Append-only events after a term-local coverage watermark form an exact tail; only contract changes or stale impact epochs require invalidation. |
| 2026-07-30 | Align term-fold coverage to immutable extent boundaries. | Exact fold-plus-tail reads need no per-posting sequence field only when no retained or replacement run straddles coverage; compaction must preserve that invariant. |
| 2026-07-30 | Store complete physical child refs inside COW directory nodes. | Logical ids alone need another global locator; bottom-up actual locators preserve bounded publication even when foreground L0 pages interleave. |
| 2026-07-30 | Use four-way geometric carry for ordinary equal-size L0 segments. | Repeated one-record rotations converged within four visible segments without touching the largest segment for every write; extent pressure remains a separate exceptional path. |
| 2026-07-30 | Compact hot-term extent pressure before the hard directory limit. | At six extents the worker merges the smallest bounded contiguous pair; unlike payload sizes do not need to wait for a tier match or force a complete-index rewrite. |
| 2026-07-30 | Separate neutral lexical facts from global BM25 statistics. | Without this, every statistics change requires whole-index impact rewriting. |
| 2026-07-30 | Treat current/experimental physical formats as rebuild-only. | The beta should not accumulate migration debt for unpublished storage formats. |
| 2026-07-30 | Keep score slots monotonic across ordinary maintenance. Superseded by CSG-I92 root-relative reuse. | Retiring a tuple version must not renumber unchanged postings or force a whole-index rewrite. |
| 2026-07-30 | Assign one score slot to one immutable heap tuple version. Superseded by CSG-I92 root-relative reuse. | Reusing a slot before reference evacuation would mix old and replacement term weights and break old-snapshot semantics. |
| 2026-07-30 | Store one tagged-by-extent four-byte value per posting. | Explicit run kinds preserve neutral lexical TF and direct semantic impacts without duplicating value arrays or branching per posting. |
| 2026-07-30 | Keep the active L0 frontier in the metapage read root, outside the immutable manifest. | Foreground O(row) appends must not republish a corpus metadata object; one metapage snapshot still binds a reader to an exact sealed and active view. |
| 2026-07-30 | Store complete object references for every manifest-owned derived surface. | A block range alone cannot prove object completeness, ownership, or checksum before recovery or attach. |
| 2026-07-30 | Persist query metadata separately from posting payloads. | Text lookup and BM25 parameters are required at read time, but retaining the legacy serialized posting matrix would duplicate index authority and storage. |
| 2026-07-30 | Reconstruct global index metadata rather than retaining the old matrix. | Segmented scoring needs params, vocabulary, document lengths, and global statistics, but posting ownership must remain exclusively in canonical payloads. |
| 2026-07-30 | Lock relation extension per immutable object, not for the complete COW bundle. | Exact object references and closure permit active-L0 pages to interleave while each object remains contiguous; the short final root switch preserves foreground concurrency. |
| 2026-07-30 | Persist the read root as a fixed checksummed blob. | Atomic publication must not depend on compiler layout, host padding, or a partially valid in-memory struct. |
| 2026-07-30 | Keep initial v3 publication behind a hidden superuser test switch. | Sealed native read parity can be qualified without exposing a storage version whose foreground CRUD path is not yet linked-L0 aware. |
| 2026-07-30 | Treat payload codec and page-envelope checksums as separate invariants. | The inner checksum detects payload-field corruption while the outer checksum proves exact immutable-object identity and page closure. |
| 2026-07-30 | Keep active text terms as normalized UTF-8 bytes until L0 sealing assigns global term ids. | Foreground mutation must make a previously unseen term searchable without rewriting immutable query metadata or moving tokenization into query attachment. |
| 2026-07-30 | Separate logical L0 mutation records from physical page fragments. | One changed row may exceed one page; corpus-independent foreground work requires a complete logical checksum and independently validated fragments rather than a hard row-size limit. |
| 2026-07-30 | Publish only complete logical L0 records. | Small records update tail and root atomically; large records become reachable only after every checked fragment exists, so readers never observe a partial record. |
| 2026-07-30 | Require contiguous logical sequence coverage inside each L0 frontier. | Exact `min..max` cardinality lets attachment prove that no logical mutation disappeared even when one record spans several pages. |
| 2026-07-30 | Keep retirement correction on the bounded dynamic path. | Query-term posting intersection gives exact live BM25 statistics without a corpus bitmap or posting rewrite; fold later removes the temporary read cost. |
| 2026-07-30 | Converge the hot working set rather than the complete corpus. | Workload fold recovers peak locality where queries pay for it while normal maintenance remains proportional to changed/index-hot data. |
| 2026-07-30 | Borrow segment durability from Tantivy, not per-segment search. | Immutable segments and similar-size merges solve ingestion; II-42 retains one global directory, score workspace, and top-k. |
| 2026-07-30 | Keep semantic completion ahead of all optional fold work. | Lexical visibility must remain immediate and document inference must remain outside foreground writes and missing-document query repair; normal query encoding remains online. |
| 2026-07-30 | Separate structural and workload convergence. | Correctness and fanout work must progress under writes; hot-term locality is a reconstructible optimization that may consume only residual capacity. |
| 2026-07-30 | Separate persistent fold from volatile warming. | Fold coverage is exact durable state; shared-cache residency is a bounded disposable latency optimization and can be prepared before the optional root switch. |
| 2026-07-30 | Track lexical visibility, semantic freshness, structural boundedness, and hot-path performance as independent progress clocks under one root. | Foreground availability and exactness must not wait for model throughput or optional locality work, while one manifest and one scorer prevent lifecycle divergence. |
| 2026-07-30 | Keep global corpus facts exact and delay only their faster read representation. | Manifest/COW/L0 state owns current BM25 facts; neutral scoring remains exact when writes invalidate an epoch-specialized hot fold. |
| 2026-07-30 | Use persistent hot folds as stable read surfaces, not as result caches. | FIII and dLSM support bounded colocation and stable hot views; query strings, result lists, and cache residency remain disposable non-authority state. |
| 2026-07-30 | Treat fold publication as a latency-only state transition. | A new COW root is selectable only after exact posting, score, tie-order, and top-k parity; workload heat may choose work but cannot authorize approximation. |
| 2026-07-30 | Track heat per posting key and act only in the worker. | HotRAP supports fine-grained hot-data retention, while II-42 must keep first-query latency free of synchronous fold or document inference. |
| 2026-07-30 | Store document-block bounds in the existing document/version COW summaries. | A separate document-block tree would duplicate update, publication, validation, recovery, and reclamation work. Subtree length summaries provide the same conservative range oracle while preserving one lifecycle. |
| 2026-07-30 | Recover static peak for the observed hot set, not every cold key. | FIII shows bounded colocation can approach contiguous performance; promising that for every unseen term would silently reintroduce a complete-corpus fold. |
| 2026-07-30 | Do not block lexical sealing on semantic inference. | Semantic freshness may lag, but model throughput must not consume the bounded active/pending frontier or stall foreground writers. |
| 2026-07-30 | Persist semantic completion as a version-state transition. | A transition can reference an older slot without duplicating or rewriting its immutable document-version owner. |
| 2026-07-30 | Make L0 rotation a short foreground-safe root switch, but keep sealing in the worker. | Crossing a hard append threshold must not perform corpus work; writes can continue in a new active chain while one immutable pending chain is sealed asynchronously. |
| 2026-07-30 | Keep immutable payload ownership with the manifest that created it. | Descendant manifests explicitly bind ancestor-owned payload object identities, allowing true copy-on-write publication instead of ownership-driven payload copying. |
| 2026-07-30 | Derive a sealing directory from prior metadata plus the new payload only. | A complete logical read directory remains atomic and query-efficient, while maintenance never reopens unchanged posting payloads merely to republish derived metadata. |
| 2026-07-30 | Preserve aborted slot reservations as immutable holes. | PostgreSQL transaction rollback must not force slot reuse, unbounded L0 retention, or a corpus-wide score-workspace renumbering. |
| 2026-07-30 | Replay immutable and linked-L0 retirements through one bounded set. | Clearing a sealed L0 frontier is safe only if its compact retirement facts remain query-visible without a corpus bitmap or historical posting scan. |
| 2026-07-30 | Treat tiered compaction as exact physical consolidation. | Compaction may change local document ids and extent layout, but it must not reinterpret posting values, remove MVCC facts, or read unselected payloads. |
| 2026-07-30 | Bound one normal compaction pass to eight segments and 64 MiB. | Pending sealing may need several resumable passes under severe fragmentation, but one worker action must never become an implicit corpus rewrite. |
| 2026-07-30 | Separate all-time exactness from working-set performance convergence. | A cold key cannot have a static contiguous first-hit cost without folding the complete corpus; the product instead guarantees bounded fragments and persistent hot-key compilation. |
| 2026-07-30 | Persist pruning metadata when a segment is already being sealed. | FIII-style local colocation and linked-block MaxScore evidence show that bounded fragments need safe block bounds as well as a fanout cap. |
| 2026-07-30 | Allow resource-separated maintenance overlap under one scheduler. | Semantic model work and immutable I/O work may use distinct headroom, but one policy authority and serialized root publication preserve a single lifecycle. |
| 2026-07-30 | Use one term-local fold mechanism for two admission classes. | Hard fanout needs a non-heat-dependent structural escape hatch when whole-segment input is too large; query heat uses the same exact representation only as an optional peak-performance optimization. |
| 2026-07-30 | Split stable query contract from immutable lexical catalog ranges. | New-term publication must be proportional to new token bytes and touched COW paths. Term records bind exact catalog refs, while one fixed scorer/model contract remains reusable across descendants. |

## Evidence Log

Add one row for every closed phase or issue.

| Date | Item | Command or artifact | Result |
| --- | --- | --- | --- |
| 2026-07-30 | CSG-0 milestone | `git show ii42-pre-convergent-segments-20260730^{}` | `9cdeb73149d878e8982f06b164c46a8e85904229` |
| 2026-07-30 | CSG-1 exactness | `ctest --test-dir build --output-on-failure` | Unit score and top-k parity passed. |
| 2026-07-30 | CSG-1 extent cost | `./build/ii42_extent_bench 250000 300 50` | Ratios for 1/2/4/8 extents: `0.9997x`, `0.9971x`, `1.0062x`, `1.0013x`; exact checksums. |
| 2026-07-30 | CSG-2 statistics change | `ctest --test-dir build --output-on-failure` | Old base postings plus a new extent exactly reproduced the expanded corpus; all five methods matched. |
| 2026-07-30 | CSG-2 neutral cost | `./build/ii42_extent_bench 250000 300 50` | Neutral contiguous `1.0966x`; neutral 8-extents `1.1051x`; impact specialization remains `1.00x`. |
| 2026-07-30 | CSG-3 format core | `ctest --test-dir build --output-on-failure` and PGXS build | Manifest round-trip and corruption/overlap/epoch validation passed in both core and extension builds. |
| 2026-07-30 | CSG-3 term directory | `ctest --test-dir build --output-on-failure`, PGXS build, and `git diff --check` | Little-endian directory round-trip passed; truncated/corrupt inputs, invalid segment/range references, and over-eight extent lists were rejected. |
| 2026-07-30 | CSG-5 zero-copy ids | `ctest --test-dir build --output-on-failure` and `./build/ii42_extent_bench 250000 300 50` | Attach-time range validation passed; impact 8-extents `1.0060x`, neutral 8-extents `1.1200x`. |
| 2026-07-30 | CSG-5 mixed read view | `ctest --test-dir build --output-on-failure` and `./build/ii42_extent_bench 250000 300 50` | Directory-driven base+new-segment replay matched a full rebuild; mixed 1/2/4/8-extents ratios to impact were `1.0826x`, `1.0917x`, `1.0880x`, and `1.0833x`, with exact checksums. |
| 2026-07-30 | CSG-3 canonical payload | `ctest --test-dir build --output-on-failure`, PGXS build, and corruption tests | Checksummed term runs, compact values, sparse slot maps, tuple-version records, and retirements round-tripped; corrupt/truncated payloads and invalid TF/impact values were rejected without mutating the prior view. |
| 2026-07-30 | CSG-3 sealed snapshot attach | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, and PG18 PGXS build | Query/scorer metadata and heap TIDs were reconstructed without posting duplication; every slot requires one immutable version owner, text lookup and segmented score parity passed, and native immutable loader assembly compiled. |
| 2026-07-30 | CSG-3 sealed bundle write | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and unpublished-directory unit case | Logical directory serialization no longer has a physical-ref cycle; the native writer emits objects in dependency order and validates one unpublished read root before AM publication. |
| 2026-07-30 | CSG-3 read-root codec | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, and PG18 PGXS build | Manifest ref, active/pending L0 frontiers, sequence, and high-water round-tripped through a fixed checksummed blob; corruption and truncation failed closed. |
| 2026-07-30 | CSG-3 metapage root read | PG18 PGXS build and `git diff --check` | V3 reads use only the checked root blob, reject relation high-water overflow, and fail closed when legacy physical fields coexist. V2 remains unchanged. |
| 2026-07-30 | CSG-5 sealed AM attach | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and `git diff --check` | Backend-local cache identity uses the checked root; sealed metadata, TIDs, and directory-backed mixed scoring attach without changing v2 DSM behavior. Nonempty linked L0 and legacy-matrix candidate paths fail closed pending native traversal. |
| 2026-07-30 | CSG-5 directory-native candidates | CMake build, PG18 PGXS build, and direct legacy-matrix reference audit | Ordered scans use canonical mixed scoring and filtered/boolean/phrase candidate generation traverses one legacy-or-segmented cursor. Remaining raw CSC reads are confined to guarded v2 sparse hot paths. |
| 2026-07-30 | CSG-I14 canonical hot loop | `./build/ii42_extent_bench 250000 300 50` | After extent-level dispatch, canonical 2/4/8-extent averages were `1.1305x`, `1.1302x`, and `1.1227x` impact baseline with exact checksums; qualification-host p95 remains open. |
| 2026-07-30 | CSG-3 page-chain envelope | `ctest --test-dir build --output-on-failure` and PGXS build | Exact page counts and terminal byte counts round-tripped; corrupt identity/checksum and malformed page boundaries failed closed. |
| 2026-07-30 | CSG-3 native object I/O | PG18 PGXS build | Relation-owned immutable chains use WAL-protected page appends, repeated ownership identity, exact range validation, and whole-object checksum verification; publication is intentionally not yet enabled. |
| 2026-07-30 | CSG-4 linked-L0 core | `ctest --test-dir build --output-on-failure` and PGXS build | Active page header/payload corruption failed closed; present, empty, absent, and over-limit frontier states were validated without adding a manifest-per-write dependency. |
| 2026-07-30 | CSG-3 read-root contract | `ctest --test-dir build --output-on-failure` and PGXS build | Manifest ownership/range, active/pending L0 ordering, next sequence, and published high-water mark validation passed; invalid cross-identity and out-of-range roots failed closed. |
| 2026-07-30 | CSG-3/5 opt-in native v3 publication | `python3 scripts/test_convergent_segment_read_smoke.py ...` | All 9 gates passed: v2/v3 text/token/ID/native-order parity, status, empty index, restart, contract drift, REINDEX recovery, fail-closed v3 mutation, and unchanged v2 mutation. |
| 2026-07-30 | Existing PG18 product regression | `python3 scripts/test_extension_regression_temp_pg.py ...` | `ii42_integration` passed against the staged library and SQL package; default v2 behavior did not change. |
| 2026-07-30 | CSG-4 L0 mutation codec | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and `git diff --check` | Numeric, UTF-8, and retirement records round-tripped with exact identity and whole-record checksums; malformed order/corruption failed closed; independent frame headers validated single- and multi-page record boundaries; read-root next-slot persistence passed. |
| 2026-07-30 | CSG-4 native L0 append | `python3 scripts/test_convergent_segment_read_smoke.py ...` | All 9 gates passed after native mutation: three text records occupied seven L0 pages, an oversized 2,000-term record crossed pages, the following small record reused its tail page, one numeric record published independently, restart preserved both frontiers, v2 mutation remained available, and query stayed fail-closed pending L0 traversal. |
| 2026-07-30 | CSG-4 checked L0 traversal | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and the 9-gate convergent smoke | Traversal proved page identity/order, cycle freedom, frame boundaries, whole-record checksums, exact sequence coverage, logical byte counts, and restart stability. |
| 2026-07-30 | CSG-4/5 insert-only L0 query overlay | `/tmp/ii42-v3-l0-overlay-smoke.json` from `scripts/test_convergent_segment_read_smoke.py` | All 9 gates passed. Sealed plus L0 text and numeric queries matched v2 scores exactly after restart; a 2,000-term cross-page record and a following tail-page append were both searchable through one mixed read view and one top-k. |
| 2026-07-30 | CSG-4/5 v3 retirement overlay | `/tmp/ii42-v3-crud-retirement-smoke.json` from `scripts/test_convergent_segment_read_smoke.py` | All 10 gates passed. Text and numeric UPDATE/DELETE plus `VACUUM (INDEX_CLEANUP ON)` matched v2 native `ORDER BY` rows and scores, retained the sealed manifest identity, and remained exact after restart. Core retirement scoring also matched a live-only full rebuild. |
| 2026-07-30 | CSG-4 transaction boundaries | `/tmp/ii42-v3-transaction-boundaries-smoke.json` from `scripts/test_convergent_segment_read_smoke.py` | All 12 gates passed. Current-transaction L0 rows were visible only to their owner; rollback, savepoint rollback, prepared-transaction invisibility, `COMMIT PREPARED`, and repeat-VACUUM idempotence were exact. |
| 2026-07-30 | CSG-4 active-to-pending rotation | `/tmp/ii42-v3-l0-rotation-smoke.json` from `scripts/test_convergent_segment_read_smoke.py` | All 13 gates passed. Ten old active records atomically became pending, a fresh active accepted two writes while pending remained unsealed, both frontiers were query-visible through one scorer, and restart preserved exact frontier identity. |
| 2026-07-30 | CSG-I37 COW payload ownership | Core unit tests, PG18 PGXS build, and `/tmp/ii42-v3-cow-ownership-smoke.json` | Manifest v6 round-tripped ancestor payload ownership, rejected future owners, and validated exact page identities. All 13 isolated lifecycle gates passed without rewriting or weakening the v2 route. |
| 2026-07-30 | CSG-I38 incremental term directory | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and `git diff --check` | The next directory built from one prior checked directory plus one new payload matched the full two-payload rebuild exactly; unchanged payload views were neither required nor read. |
| 2026-07-30 | CSG-I39 aborted slot holes | Core unit tests, PG18 PGXS build, and `git diff --check` | Strict hole records round-tripped, occupied their zero-length metadata slot, and caused posting references to fail closed. The PG18 TID-map build explicitly skips the hole flag. |
| 2026-07-30 | CSG-I41 immutable retirement replay | Core unit tests, PG18 PGXS build, `git diff --check`, and `/tmp/ii42-v3-immutable-retirement-read-smoke.json` | Frozen retirement records were globally sorted and deduplicated without reading posting runs; unsafe records failed closed. Sealed attach now validates live statistics, and all 13 isolated CRUD, MVCC, rotation, restart, and parity gates passed. |
| 2026-07-30 | CSG-I45 COW append writer | CMake build, core tests, PG18 PGXS build, and `git diff --check` | The writer preflights ancestor closure and the incremental directory before page I/O, retains all ancestor payload references, writes one pending payload plus replacement metadata, and leaves the metapage switch to a latest-root compare-and-publish step. |
| 2026-07-30 | CSG-I46 retirement statistics | Core tests, PG18 PGXS build, `git diff --check`, and `/tmp/ii42-v3-retirement-length-smoke.json` | L0 record v2 persisted exact retired-version length, mixed replay checked it against document metadata, and all 13 isolated CRUD, MVCC, restart, parity, and rotation gates passed. |
| 2026-07-30 | CSG-I47 raw/live DF contract | Core tests, PG18 PGXS build, `git diff --check`, and `/tmp/ii42-v3-raw-df-retirement-smoke.json` | Manifest validation accepted raw posting DF above live `N` only within the monotonic slot bound; mixed scoring rejected any retirement-corrected live DF above visible `N`; all isolated lifecycle gates passed. |
| 2026-07-30 | CSG-I48 self-contained retirements | Core tests, PG18 PGXS build, `git diff --check`, and isolated v3 lifecycle smoke | Segment payload v2 round-tripped exact retired length in a fixed 32-byte record, rejected nonzero reserved state, and retained rebuild-only storage semantics. |
| 2026-07-30 | CSG-I49 pending seal publication | Core tests, PG18 PGXS build, `git diff --check`, and `/tmp/ii42-v3-pending-seal-postfix.json` | The worker safely classified pending XIDs, compiled only that frontier, reused ancestor payloads, extended the vocabulary without invalidating immutable payloads, and atomically published a second sealed segment while preserving the two-record active L0. All 13 CRUD, MVCC, 2PC, rotation, restart, and query gates passed. |
| 2026-07-30 | CSG-I50 exact selective merge core | `cmake --build build --parallel 8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and `git diff --check` | Two selected payloads consolidated without opening an unselected payload path. The oracle preserved lexical-neutral, semantic-impact, lexical-impact, aborted-hole, and retirement data exactly; directory replacement reduced selected extents while keeping one global read directory. |
| 2026-07-30 | CSG-I51 bounded replacement COW | Core root-transition tests, PG18 PGXS build, and `git diff --check` | A bounded loader opens only the selected descriptor range. The writer reuses unselected payload/query-contract objects and emits only replacement payload, directory, and manifest objects; physical-only publication preserves concurrent active and immutable pending L0 frontiers exactly. |
| 2026-07-30 | CSG-I52 native selective compaction | `/tmp/ii42-v3-selective-compaction.json` from the 14-gate PG18 lifecycle smoke | Four sealed segments with 66,848 input bytes became one 66,508-byte payload. Query rows/scores, 13-document statistics, active and pending L0 frontiers were exact before/after publication and restart; CRUD, MVCC, 2PC, retirement, and v2 parity gates remained green. |
| 2026-07-30 | CSG-I64 physical COW term pages | `/tmp/ii42-cow-physical-smoke.json`, core tests, PG18 PGXS build, and `git diff --check` | Seven real relation-owned COW objects were written bottom-up. A nonempty term matched the flat-directory DF/extent oracle through one bounded radix path before and after restart. All 18 convergent v3 parity, CRUD, MVCC, rotation, compaction, and restart gates passed. |
| 2026-07-30 | CSG-I53 sustained geometric convergence | `/tmp/ii42-v3-sustained-compaction.json` from the 15-gate PG18 lifecycle smoke | Thirty-two forced rotations exercised ten bounded tier compactions. Visible immutable segments never exceeded four and converged to two; all 33 rows, exact v2 scores, pending drain, and restart identity passed. |
| 2026-07-30 | CSG-I55 non-uniform extent pressure | `/tmp/ii42-v3-extent-pressure.json` from the 16-gate PG18 lifecycle smoke | Payloads generated from 16 through 100,000 numeric atoms reached six visible segments without a same-tier four-way match. The worker selected two adjacent segments and read 960 bytes, reduced fanout to five, and preserved all seven v2 query rows/scores plus restart identity. |
| 2026-07-30 | CSG-I54 linked-L0 debt observability | `/tmp/ii42-v3-linked-debt-status.json`, core tests, and isolated `ii42_integration` | Public status, details, and raw cache diagnostics agreed on exact linked-L0 records, bytes, upserts, and retirements. CRUD exposed four upserts plus two retirements; active one-record frontiers survived compaction and restart while all 16 native gates remained green. |
| 2026-07-30 | CSG-I57 semantic L0 state codec | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and `git diff --check` | L0 record v3 round-tripped exact completion impacts and bounded quarantine state, rejected invalid impact/order/fingerprint/retry shapes, checksum corruption, and lexical/semantic decoder confusion. |
| 2026-07-30 | CSG-I57 immutable semantic transitions | `cmake --build build -j8`, `ctest --test-dir build --output-on-failure`, PG18 PGXS build, and `git diff --check` | Manifest v7 and payload v3 round-tripped fixed-width completion state. A semantic-only payload referenced an older owner slot, and selective merge produced one slot, one owner, and one latest transition while rejecting fingerprint drift. |
| 2026-07-30 | CSG-3B COW term-map core | Clean CMake build, core tests, and ASan/UBSan core tests | Fixed 16-term leaves and sparse radix paths preserved prior roots, updated only three touched leaves plus 15 nodes, matched the flat append/DF oracle exactly, and rejected checksum corruption. Physical relation publication remains open. |
| 2026-07-30 | CSG-I58/I62/I66 bounded COW maintenance | `/tmp/ii42-cow-v8-bounded-maintenance-smoke.json`, core and ASan/UBSan tests, PG18 PGXS build, `py_compile`, and `git diff --check` | Manifest v8 pending seal and selective replacement path-copied only touched externally stored COW leaves/root paths, kept raw DF in leaves, and avoided a flat-directory or manifest-wide DF rebuild. All 18 native parity, CRUD, MVCC, rotation, compaction, pressure, restart, and sustained-convergence gates passed. |
| 2026-07-30 | CSG-I59 append-only lexical catalog | `/tmp/ii42-cow-v9-lexical-catalog-smoke.json`, core plus ASan/UBSan tests, PG18 PGXS build, staged `ii42_integration`, `py_compile`, and `git diff --check` | All 20 native gates passed. A fixed 96-byte query contract retained the same physical ref and checksum while vocabulary grew from 28 to 2,039 terms. One new 2,011-term catalog was appended, unseen-term queries survived restart, and selective compaction preserved all catalog identities exactly. The codec rejects noncanonical ranges, while COW append rejects a missing descendant catalog only for an existing lexical-catalog lineage and keeps numeric vocabulary growth valid. |
| 2026-07-30 | CSG-I60/I67 bounded-tail term fold | `/tmp/ii42-convergent-fold-tail-advance-smoke.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | A term-local fold published through one COW leaf/root path, removed covered source extents from that term's read authority without changing raw DF, and preserved exact native rows/scores through restart. Advancing from the prior fold while loading only one touched tail payload matched a direct full-prefix fold byte-for-byte; all 21 isolated native lifecycle gates passed. |
| 2026-07-30 | CSG-I72 fold-aware COW compaction | `/tmp/ii42-convergent-fold-aware-compaction-smoke.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | A real fold patch followed by a two-segment replacement retained the fold, raw DF, and zero covered extents while all other terms used the replacement segment. A replacement containing the folded term on both sides of its watermark failed before publication. All 21 isolated native lifecycle gates remained green. |
| 2026-07-30 | CSG-I70 bounded structural-fold worker | `/tmp/ii42-convergent-structural-term-fold-smoke.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | With whole-segment compaction disabled only through a superuser test setting, normal maintenance selected the pressured COW term twice, consumed one complete immutable extent per action, and left five source extents. Every action stayed within one segment and 256 input bytes, a later tail sealed normally, v2/v3 rows and scores remained exact after restart, and all 23 isolated native lifecycle gates passed. |
| 2026-07-30 | CSG-I72 fold-safe compaction selection | `/tmp/ii42-convergent-fold-safe-compaction-smoke.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | A normal four-segment tier candidate crossed one inherited neutral-fold watermark. Touched-leaf preflight rejected it before merge, selected a two-segment 512-byte tail-only subrange, and published through the regular worker. Exact v2/v3 rows and scores, the concurrent active L0, and restart all passed; all 25 isolated native lifecycle gates remained green. |
| 2026-07-30 | CSG-I73 conflict-targeted fold-forward | `/tmp/ii42-convergent-fold-forward-smoke.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | A forced two-segment tier candidate had no legal compaction subrange because its first segment was folded and its second was tail. The worker retained the conflict term and boundary, advanced one 256-byte term-local tail, and then compacted the original 512-byte pair on the next pass. The active L0 remained query-visible, v2/v3 rows and scores were exact, restart parity passed, and all 27 isolated native lifecycle gates remained green. |
| 2026-07-30 | CSG-I32 manifest v9 document COW publication | `/tmp/ii42-doc-cow-manifest-v9-smoke.json`, core tests, PG18 PGXS build, and `git diff --check` | Initial publication wrote one checked document/version radix closure; ordinary append loaded only affected old slots and path-copied touched objects; fold and compaction retained the ancestor-owned root. Full attach/restart validated recursive closure and live-count parity. CRUD retirement, active/pending rotation, seal, fold, compaction, restart, and sustained writes passed all 27 isolated native gates. Semantic maintenance consumption remains open under CSG-I57. |
| 2026-07-30 | CSG-I57 lexical-first pending seal | `/tmp/ii42-lexical-first-seal-smoke.json`, core tests, PG18 PGXS build, and `git diff --check` | Convergent eventual-SAE foreground UPSERT records a model-input fingerprint. Safe pending seal no longer waits for inference: committed versions become semantic-pending in the same document COW publication and the lexical segment carries pending state. Realtime convergent-SAE writes fail closed, while all 27 BM25 v3 CRUD, MVCC, rotation, seal, fold, compaction, restart, and convergence gates remained green. Initial v3 semantic publication and worker transition consumption remain open. |
| 2026-07-30 | CSG-I57 native SAE lifecycle | `/tmp/ii42-convergent-sae-lifecycle.json` from `scripts/test_convergent_sae_lifecycle_smoke.py` | All 8 gates passed through the public native route with a real model contract. Fresh v3 build was complete; INSERT and indexed UPDATE were lexically visible before inference; worker completion changed semantic scores; DELETE was hidden immediately; VACUUM retirements sealed to three live documents; and cold restart preserved exact rows, scores, and converged status. |
| 2026-07-30 | CSG-I68/I75 global document-block bound oracle | Core unit tests, CMake build, and `ctest --test-dir build --output-on-failure` | Global document-slot blocks produced conservative lexical bounds for all five BM25 methods and both query-weight signs. Direct semantic and lexical-impact extrema bounded signed contributions, while non-monotonic mapped runs failed closed. No runtime pruning or payload-format claim is made yet. |
| 2026-07-30 | CSG-I68/I75 persistent posting-block metadata | `/tmp/ii42-convergent-segment-block-metadata.json`, fresh core and ASan/UBSan tests, clean PG18 PGXS build, `py_compile`, and `git diff --check` | Query contract v3 fixed one global block shift; segment payload v4 and fold v2 persisted canonical checked block ids, posting ranges, TF extrema, and signed-impact extrema. Corruption failed closed, attached read extents retained block slices, and all 27 native CRUD, rotation, seal, fold, compaction, extent-pressure, and restart gates passed. PGXS now rebuilds every extension object after any product-header change. The global pruning scheduler and document-block length directory remain open. |
| 2026-07-30 | CSG-I68/I75/I76 global block-max native scoring | `/tmp/ii42-convergent-blockmax-smoke-isolated.json`, `/tmp/ii42-convergent-sae-blockmax-smoke-isolated.json`, core tests, clean PG18 PGXS build, and `git diff --check` | Document COW v2 added checked subtree length summaries and bulk contract-block derivation without a second metadata tree. Linked L0 builds transient posting blocks and extends document extrema. One global scheduler combines folded prefix, immutable tail, L0, lexical-neutral, lexical-impact, semantic-impact, signed query weights, retirements, and visibility catch-up through one heap. A focused core case proved actual block skipping with exact top-k; missing optional metadata falls back to exact scoring. All 27 BM25 and 8 SAE native lifecycle gates passed. |
| 2026-07-31 | CSG-I34/I77 workload heat and native COW fold | `/tmp/ii42-convergent-posting-heat-batching.json`, `/tmp/ii42-convergent-sae-posting-heat-batching.json`, isolated `ii42_integration`, fresh core ASan/UBSan tests, clean PG18 PGXS build, `py_compile`, and `git diff --check` | A bounded backend-local table and decayed shared heavy-hitter table drive root-stable optional fold admission without correctness dependency. A 70-key query caused zero shared flushes through query 31 and one flush at query 32; its 64 retained observations plus bounded set-associative replacements were exact. A hot three-extent term published one COW fold, reduced two physical surfaces, preserved v2/v3 rows and scores, rejected stale-root heat, and survived restart. All 30 BM25, 8 real-model SAE lifecycle, and default v2 extension regression gates passed. macOS ASan/UBSan passed with leak detection disabled because Apple ASan does not support `detect_leaks=1`. |
| 2026-07-31 | CSG-I32 document-COW VACUUM | `/tmp/ii42-document-cow-vacuum-smoke.json`, core tests, clean PG18 PGXS build, and `git diff --check` | Convergent VACUUM stopped materializing sealed posting payloads. It enumerated immutable TIDs through checked document COW leaves, merged active/pending L0 retirement state, appended only new RETIRE records, and preserved v2/v3 CRUD, repeat-VACUUM idempotence, compaction, restart, and query parity across all 44 native gates. |
| 2026-07-31 | CSG-I40 safe snapshot horizon | `/tmp/ii42-old-snapshot-horizon-smoke.json`, `py_compile`, and `git diff --check` | A repeatable-read reader retained its old snapshot while a concurrent committed INSERT became visible to a new reader. Normal maintenance rotated the active L0 but returned `xid_horizon` instead of freezing the pending transaction outcome; after the old reader ended, the same pending frontier sealed and exact query parity resumed. All 45 native lifecycle gates passed. |
| 2026-07-31 | CSG-I57 stale and HOT semantic publication | `/tmp/ii42-semantic-hot-race.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | Model output is staged before publication and revalidated through PostgreSQL's visible tuple chain plus the exact input fingerprint. A concurrent indexed UPDATE during an injected post-inference pause produced `semantic_completed=0` and `semantic_retired=1`; an empty terminal transition drained the replaced immutable slot. A concurrent unindexed HOT update changed CTID without emitting an L0 UPSERT and retained the valid completion with `semantic_completed=1` and `semantic_retired=0`. Both current versions converged with zero semantic debt, and all 10 real-model lifecycle gates passed. |
| 2026-07-31 | CSG-I57 post-append crash recovery | `/tmp/ii42-semantic-crash-recovery.json`, PG18 PGXS build, `py_compile`, and `git diff --check` | PostgreSQL was stopped in immediate mode after semantic completion had appended its L0 transition but before the maintenance transaction committed. Recovery rejected the aborted transition and retained the original exact `sealed_pending=1` debt. A normal retry changed the target score from lexical-only `2.269779` to semantic-complete `60.355831`, drained pending work to zero, and all 11 real-model lifecycle gates passed. |
| 2026-07-31 | CSG-I6/I16/I65 exact reachability and trailing cleanup | `/tmp/ii42-csg6-reachability-smoke.json`, `/tmp/ii42-convergent-sae-reachability-smoke.json`, fresh core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | A root-derived inventory covered manifest-owned objects, recursive ancestor-owned term/document COW closures, embedded fold/catalog refs, payloads, semantic segments, and linked L0 pages. Exact duplicate refs deduplicated and partial overlap failed closed. A native reader forced nonblocking `reader_fence_busy`; after it exited, the worker truncated exactly the unpublished suffix without changing rows/scores, and restart retained zero tail debt. Interleaved interior orphans were counted but not reused. All 33 isolated BM25 lifecycle and 8 real-model SAE lifecycle gates passed. |
| 2026-07-31 | CSG-I6/I16 reader-fenced interior reuse | `/tmp/ii42-reuse-crash-smoke.json`, `/tmp/ii42-reuse-sae-smoke.json`, fresh core ASan/UBSan tests, clean PG18 PGXS build, `py_compile`, and `git diff --check` | The exact reachability complement fed a best-fit per-maintenance allocator. A live old reader made maintenance append with `reused_blocks=0`; after release, the next seal reused 14 interior blocks. Reused pages used Generic WAL full-page images, and an immediate-stop crash recovery preserved exact queries and reachability. All 35 isolated BM25 lifecycle and 8 real-model lexical-first SAE lifecycle gates passed. |
| 2026-07-31 | CSG-7 native hot-path matrix | `scripts/benchmark_convergent_query_states.py` and `docs/performance/data/diagnostics/convergent-query-states-2026-07-31/` | Three independent 40,000-document PG18 clusters returned identical ids and scores in static, three-segment, and workload-folded states. Three-extent p50/p95 medians were `1.034x`/`1.042x` static; folded paired-static p50/p95/QPS medians were `1.003x`/`1.004x`/`1.000x`. Every fold consumed three hot-term extents, reduced two query surfaces, and reused 49 unreachable blocks without corpus compaction. Qualification-host and mixed/cold matrices remain open. |
| 2026-07-31 | CSG-I36/I78/I81 foreground headroom and background fold | `/tmp/ii42-convergent-scheduler-headroom-smoke.json` from `scripts/test_convergent_segment_read_smoke.py` | All 36 gates passed. Empty numeric v3 creation no longer crashes; one pending L0 retained three exact active records in reserved headroom; workload heat alone woke the worker and published one exact persistent fold; restart, COW, CRUD, MVCC, reclamation, and v2 parity remained green. |
| 2026-07-31 | CSG-I80 sealed semantic debt discovery | `/tmp/ii42-convergent-sae-scheduler-smoke.json` from `scripts/test_convergent_sae_lifecycle_smoke.py` | All 8 real-model gates passed. INSERT was lexical-first, lexical sealing cleared both L0 frontiers, one background touch rediscovered the remaining semantic-pending document through the COW summary, and completion converged without foreground inference or a corpus scan. |
| 2026-07-31 | CSG-I79/I82 unified maintenance authority | `/tmp/ii42-convergent-unified-scheduler-smoke.json` and `/tmp/ii42-convergent-unified-scheduler-sae-smoke.json` | All 37 native gates and all 8 real-model SAE gates passed. With structural and heat-only debt present, public `maintain_due(1)` first rotated the mandatory frontier; after it converged, the same C entrypoint published the exact heat fold. The worker independently rediscovered heat-only and sealed semantic COW debt, preserving lexical-first visibility, CRUD, restart, and exact rows/scores. |
| 2026-07-31 | CSG-I83 standby replay preload | `scripts/test_shared_preload_standby_auto_preload.py --timeout 20` | The initial and WAL-replayed replacement generations both became shared-resident. Recovery catalog reconciliation ran twice, the replacement was visible in about seven seconds, and all explicit plus automatic durable-maintenance routes remained no-ops. |
| 2026-07-31 | CSG-I84 runtime oracle boundary | `scripts/test_runtime_service_privilege_smoke.py` | The ordinary application role received the owner/superuser boundary before semantic payload access, while owner-visible runtime service and query behavior remained valid. |
| 2026-07-31 | CSG-I85 SAE output-mode separation | `scripts/test_runtime_service_privilege_smoke.py` and `/tmp/ii42-convergent-post-output-split-sae-smoke.json` | Legacy v2 unified publication passed the runtime privilege smoke. Convergent v3 passed all eight real-model lexical-first, completion, CRUD, VACUUM, and restart gates with `all_gates_passed=true`. |
| 2026-07-31 | CSG-I86 dual-coverage COW foundation | Core unit tests, PG18 PGXS build, isolated `ii42_integration`, and `git diff --check` | COW term-map v6 persisted separate major/minor fold references and complete-extent coverage. A two-generation major-then-minor round trip removed the covered raw tail, cold-attached both exact intervals through one global scorer, included both objects in reachability, rejected a minor without a major, and matched the unfurled score oracle. Worker carry, promotion, prewarm, and sustained-write qualification remain open. |
| 2026-07-31 | CSG-I86 geometric worker closure | `/tmp/ii42-dual-fold-write-amplification-smoke.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | All 38 native gates passed. A one-posting tail left the 240-byte minor unchanged; 328 new posting bytes then carried it to 568 bytes. The 568-byte minor qualified against a 592-byte major, and zero-extent promotion produced one 936-byte major. Every intermediate state matched v2 rows/scores, survived restart, and retained the existing 32-rotation geometric segment-convergence proof. Publication read back the checked fold before its root switch. |
| 2026-07-31 | CSG-I86 converged performance gate | `scripts/benchmark_convergent_query_states.py` and `docs/performance/data/diagnostics/convergent-query-states-2026-07-31/run-v2-dual-fold.json` | The v2 40,000-document paired matrix made converged performance blocking. Static and folded top-100 ids/scores were identical. Folded/static mean, p50, p95, p99, and QPS ratios were `0.987x`, `0.980x`, `0.958x`, `1.019x`, and `1.013x`; all declared equivalence gates passed. |
| 2026-07-31 | Dual-fold SAE lifecycle regression | `/tmp/ii42-dual-fold-convergent-sae-smoke.json` from `scripts/test_convergent_sae_lifecycle_smoke.py` | All eight real-model gates passed on the same staged binary. Lexical-first INSERT/UPDATE, asynchronous semantic completion, DELETE MVCC, VACUUM retirement convergence, and cold-restart score identity remained intact. |
| 2026-07-31 | CSG-I7 epoch-bound impact specialization | `/tmp/ii42-impact-fastpath-native-smoke-v2.json`, core tests, PG18 PGXS build, `py_compile`, and `git diff --check` | All 44 native gates passed. Root 36 selected an exact impact image at coverage 89/epoch 15; active L0 immediately disabled it. Bounded neutral fold, promotion, and impact COW actions rebuilt coverage 91 at epoch 17. VACUUM retirement disabled it again; sealed retirement advanced epoch 18 and rebuilt an eligible image with one retired slot. Cache clear and immediate-stop recovery retained exact TIDs/scores and the same selected root 46 image. |
| 2026-07-31 | CSG-I10 materialized-impact peak closure | `scripts/benchmark_convergent_query_states.py`, `run-v3-impact-40k.json`, and `run-v3-impact-250k.json` | Both committed-source paired matrices passed every exactness and performance gate. Impact-specialized versus legacy materialized mean/p50/p95/p99/QPS ratios were `0.976/0.978/0.973/0.980/1.024` at 40k and `0.977/0.968/1.007/0.991/1.023` at 250k. Maximum score difference was `0.0`; the 250k run covered five actual segments created by bounded byte pressure. |
| 2026-07-31 | CSG-I71 sparse pending-seal payload | `/tmp/ii42-csg71-sparse-seal-smoke-fresh.json`, `/tmp/ii42-csg71-convergent-sae-lifecycle.json`, focused headroom replay, core tests, PG18 PGXS build, and `git diff --check` | Pending seal no longer clones the full contract or builds vocabulary-sized DF/IDF/offset arrays. A one-million-term core case built three postings and two canonical runs with allocations proportional to changed entries. The fresh native BM25 lifecycle passed 45 gates without server errors, the real-model lexical-first SAE lifecycle passed all 11 CRUD/HOT/crash/VACUUM/restart gates, and a focused reserved-headroom replay passed. Cold text catalog reverse-map reconstruction remains CSG-I71 work. |
| 2026-07-31 | CSG-I71 cold reverse-map measurement | `/tmp/ii42-csg71-cold-text-seal.json` from `scripts/benchmark_convergent_text_seal.py` | Three cold repetitions per vocabulary size gave median pending-seal times of 9.2 ms at 2,000 terms, 86.7 ms at 20,000 terms, and 452.9 ms at 100,000 terms. The monotonic vocabulary-shaped cost remains after sparse payload construction, so a manifest-owned reconstructible COW lexical lookup is required before CSG-I71 can close. |
| 2026-07-31 | CSG-I71 COW lexical-lookup core | Core unit tests, ASan/UBSan core tests, PG18 PGXS build, and `git diff --check` | A packed 64-way hash trie mapped exact normalized bytes to contiguous stable ids without one-object-per-term overhead. Three-term suffix admission retained the complete prior root, read at most one bucket per changed key, wrote only changed buckets/shared paths, distinguished colliding radix routes by full bytes, round-tripped the canonical codec, and rejected checksum corruption. A separate 100,000-term case admitted two terms while reading at most two buckets/two radix paths and writing under 512 KiB. Manifest/page publication and the native cold-seal replacement remain open. |
| 2026-07-31 | CSG-I71 restart-safe lexical lookup | Core unit tests, fresh ASan/UBSan tests, PG18 PGXS build, clang static analysis, and `git diff --check` | The COW lookup codec now embeds complete child page locators plus inner and outer checksums and prepares/binds objects bottom-up. A fake immutable page store freed the source trees, cold-loaded and recursively validated the old root, built a suffix patch by reading only touched paths, published a new owner-scoped root, retained the old root, and rejected payload/ref corruption. Manifest v10, native relation-page publication, reachability, and cold-seal cutover remain open. |
| 2026-07-31 | CSG-I71 manifest v10 lexical root | Core unit tests, manifest round-trip/corruption tests, PG18 PGXS build, and `git diff --check` | Manifest v10 appends one checked lexical-lookup root ref and immutable nonzero hash seed without moving prior fields. Validation covers flag/ref/seed agreement, kind/owner, every manifest-owned range, payload overlap, published high watermark, and the manifest checksum. Numeric or not-yet-migrated manifests retain an explicitly absent root/zero seed. Native relation-page publication and cold-seal cutover remain open. |
| 2026-07-31 | CSG-I71 native lexical-lookup publication | `/tmp/ii42-csg71-lexicon-native-fresh.json`, core tests, PG18 PGXS build, and `git diff --check` | Fresh text publication wrote a checked lookup closure into the index relation. New-term seal path-copied only suffix paths; no-term append, fold, and compaction retained the prior immutable root and seed. Recursive reachability covered lookup descendants. All 45 native CRUD, rotation, fold, compaction, reader-fence, reclamation, restart, and REINDEX gates passed. Cold worker lookup cutover and the fixed-vocabulary scaling rerun remain open. |
| 2026-07-31 | CSG-I71 bounded cold seal closure | `/tmp/ii42-csg71-bounded-text-seal-exact.json`, `/tmp/ii42-csg71-bounded-seal-lifecycle-exact.json`, and `/tmp/ii42-csg71-bounded-seal-sae-lifecycle-exact.json` | Pending seal resolves only unique changed terms through the native lookup and publishes append-only. With two changed terms, 2k/20k/100k vocabulary medians were 1.29/1.51/1.93 ms. All 45 native lifecycle gates and all 11 real-model SAE lexical-first/completion/HOT/crash/VACUUM/restart gates passed. Reader-fenced compaction reused zero blocks under an old reader and ten after release. |
| 2026-07-31 | CSG-I88 optional-reclamation scaling | `/tmp/ii42-csg88-reclamation-scaling.json` from `scripts/benchmark_convergent_reclamation.py` | Three cold repetitions compacted the same four small segments with exactly 1,664 input bytes and two changed terms per segment. Median latency grew from 5.74 ms at 2,000 existing terms to 63.83 ms at 20,000 and 285.88 ms at 100,000, while result cardinality remained exact and 11-12 interior blocks were reused. The remaining cost is whole-root reachability discovery, so routine compaction requires bounded manifest-authenticated retirement evidence. |
| 2026-07-31 | CSG-I88 bounded retirement evidence | `/tmp/ii42-csg88-retirement-scaling.json`, `/tmp/ii42-csg88-retirement-native-v3.json`, and `/tmp/ii42-csg88-retirement-sae-v2.json` | Manifest v11 carries a checked bounded retirement set, and routine optional maintenance builds its best-fit allocator directly from that set rather than a root inventory. Fixed-input medians became 1.27/1.27/1.56 ms at 2k/20k/100k vocabulary, every run retained five exact results and reused four blocks, all 46 native lifecycle gates passed, and all 11 real-model SAE lifecycle gates passed. |
| 2026-07-31 | CSG-I89 exact transition retirement | `/tmp/ii42-csg89-fixed-churn-toggle.json`, `/tmp/ii42-csg89-sae.json`, core tests, clean PG18 PGXS build, `py_compile`, and `git diff --check` | Term, document, and lexical-lookup COW patches return their exact superseded objects; pending seal also returns every consumed linked-L0 page. The strengthened native lifecycle passed 48/48 gates, including exact `14/14` and `118/118` hint/interior equality. Real-model SAE lifecycle remained 11/11. A true 24-cycle four-row UPDATE/VACUUM matrix stayed v2 TID/score exact and ended at `591/591` retired/unreachable blocks. |
| 2026-07-31 | CSG-I90 fixed-live-set growth diagnosis | `/tmp/ii42-csg89-fixed-churn-toggle.json` | Complete retirement evidence did not produce physical convergence: the published high-water mark grew from 40 to 608 blocks while the reachable live set stayed between 16 and 19 blocks. Sixteen bounded compactions each reused seven blocks, proving that optional COW reuse works but foreground linked-L0 and mandatory append-only seal remain outside the reusable-page allocator. Range capacity is not the blocker: the final exact evidence occupied only four of 64 ranges. |
| 2026-07-31 | CSG-I90/I91 page reuse and bounded history closure | `/tmp/ii42-csg91-history-barrier-final.json`, core tests, clean PG18 PGXS build, `py_compile`, and `git diff --check` | Full native lifecycle passed 50/50. Reader-fenced FSM handoff and marker validation reduced 48-cycle growth from 608 to 79 blocks. COW-authoritative attach plus bounded retirement filtering kept alternating compaction inputs near 1,248 and 1,888-1,976 bytes. Delete-all compaction emitted an empty history barrier, remained query-ready, accepted a new active-L0 row, converged, and survived immediate-stop restart. Remaining HWM steps at cycles 16/31/46 exactly match permanent document-slot allocation and are isolated to CSG-I92. |
