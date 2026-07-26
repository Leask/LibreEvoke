# Unified Delta Cache Design and Full-Overlay Baseline

Date: 2026-07-26

## Decision

The product keeps one `ii42` relation, one durable mutation delta, and one
generation lifecycle. Derived query acceleration is a reconstructible cache
family:

- `LEXICAL_DELTA_CACHE` for `sae=false`.
- `UNIFIED_DELTA_CACHE` for `sae=true`.

The unified cache is not a sidecar index. It has no relation, WAL stream,
scheduler, generation number, or publication lifecycle of its own. Its
identity is the exact relation generation and delta identity already owned by
the index.

## Measured baseline

The baseline uses 256 compacted base documents, a fixed eventual-consistency
generation, one pre-encoded query, `top_k=20`, and seven warm runs per level.
The full raw result is in
`docs/performance/data/raw/unified-delta-full-overlay-baseline-2026-07-26.json`.

| Delta docs | Warm p50 ms | Warm p95 ms | p95/base | Base docs scanned |
|---:|---:|---:|---:|---:|
| 0 | 0.547 | 0.740 | 1.00x | 0 |
| 1 | 1.546 | 1.723 | 2.33x | 256 |
| 32 | 1.735 | 2.358 | 3.19x | 256 |
| 256 | 2.423 | 2.493 | 3.37x | 256 |
| 1000 | 4.422 | 4.757 | 6.43x | 256 |

The current implementation therefore has a discontinuity: any unified delta,
including one document, changes query execution from native posting traversal
to full base-document enumeration. The cost is not primarily cache creation;
the scorer reconstructs the live corpus, recomputes lexical statistics and
semantic pruning, and checks every live document for every query atom.

The mutable lifecycle suite passed 46 of 47 gates after adding diagnostics.
All CRUD, eventual overlay/compaction parity, restart, crash, REINDEX, and BM25
gates passed. The unrelated frozen short-text runtime fingerprint remains
different from its stored historical digest; single/batch numerical parity
still passed.

## Exactness constraint

A delta-only mini-index cannot exactly reproduce the current oracle with the
existing base payload. The full overlay currently recomputes:

1. Live document count and average document length.
2. Lexical document frequency and BM25 impact.
3. The global semantic posting budget.
4. The rank-boundary extra semantic atom selected across all live documents.
5. Per-atom top impact heads after those changes.

Caching only delta documents while continuing to use base-only precomputed
heads would be approximate. That is rejected by the `1e-6` score-parity
requirement.

## Target data shape

The durable base generation must carry enough immutable atom-oriented metadata
to evaluate a changed delta without enumerating base documents:

- Base total document length.
- Lexical atom starts and postings `(doc_ord, term_frequency)`.
- Semantic frontier atom starts and postings `(doc_ord, local_rank)`, sorted
  by impact.
- Semantic rank-level starts and document ordinals, sorted by the exact global
  pruning tie-break.
- Existing doc-oriented lexical TF, semantic frontier, selected document
  vectors, impact heads, TIDs, and document lengths.

The reconstructible unified delta cache contains only mutation-proportional
data:

- Delta document TID, ordinal, length, lexical TF rows, and semantic frontier.
- Delta lexical and semantic atom-oriented posting lists.
- Delta semantic rank-level candidates.
- Tombstoned base document ordinals.
- Block metadata for bounded traversal.
- Exact relation/delta identity.

Tombstone adjustments inspect only referenced base documents. The cache builder
must never enumerate or copy all base documents.

## Query algorithm

For each snapshot:

1. Attach the exact shared unified cache, or build a bounded local delta-only
   cache for a small unpublished delta.
2. Determine visible delta documents and effective tombstones through heap
   visibility.
3. Compute:

   ```text
   N_effective  = N_base - visible_tombstones + visible_delta
   DL_effective = DL_base - tombstoned_DL + delta_DL
   DF_effective = DF_base - tombstoned_DF + delta_DF
   ```

4. Reconstruct the semantic budget from base rank counts plus delta/tombstone
   adjustments. Represent the selected extra boundary by its exact ordered
   cutoff, not a corpus-sized bitmap.
5. Merge base and delta posting iterators for each query atom, filter
   tombstones, and retain the exact impact head.
6. Score the union in one accumulator and perform one top-k merge.

The full-overlay implementation remains available only as a differential test
oracle.

## Delivery gates

Implementation advances only in this order:

1. Add diagnostics and freeze the current oracle baseline.
2. Extend the base payload with exact atom/rank metadata; prove delta-zero
   result and latency parity.
3. Build a backend-local unified delta cache and prove randomized CRUD parity.
4. Publish the same immutable payload through the existing shared arena and
   exact delta identity.
5. Remove normal-runtime full overlay and retain an explicit test-only oracle.
6. Run lifecycle, concurrency, restart/crash, replication, and performance
   qualification.

Promotion requires:

- Random CRUD top-k, TID, and score parity within `1e-6`.
- Zero base-document full-scan count whenever delta records exist.
- Delta 1-32 warm p95 at most `1.15x` compacted base.
- Threshold-size delta warm p95 at most `1.30x` compacted base and at least
  `10x` faster than the old full overlay on a representative larger corpus.
- No per-query memory growth proportional to base document count.
- One shared cache publication per exact delta identity under 32 backends.
- No second durable delta, relation, scheduler, or lifecycle.

