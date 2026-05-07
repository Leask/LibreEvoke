# BM25v Tail Vector-Upper Hot-Path Checkpoint

This checkpoint moves `BM25VU2` from an offline diagnostic payload into an
opt-in PostgreSQL source-union scheduler:
`source_aware_verify_tail_vector_upper`.

The new scheduler keeps the existing `source_aware_verify` exactness contract.
It only uses direct BM25VU2 vector-upper rows when the per-query guard predicts
both fewer rows and fewer payload bytes than the legacy code/error range-read
path. Otherwise it falls back to the existing vector-upper reader.

## Implementation

- `BM25VU2` is validated from the shard-forest section directory only when the
  new scheduler is selected. Existing schedulers do not pay the lookup cost.
- The payload is a fixed row projection:
  `(row_id u64, error f32, flags u32, code bytes)`.
- The PostgreSQL reader recomputes the same query-dependent vector upper bound
  as the legacy path: `l2_code(code, mins, steps, query) - error`, clamped to
  zero and normalized by the same fixed L2 score transform.
- The guard is intentionally conservative: it requires a present section,
  fewer rows than the legacy grouped range read, and fewer estimated payload
  bytes.

## Medium A/B

Dataset: BEIR SciDocs BGE-M3 fixture, first 10k docs, q5/q11/q14, repeat 5,
field-term-family hIVF shard forest, local PostgreSQL 18.

| Scheduler | Exact | Full-oracle exact | Mean ms | Exact evals | Vector-upper rows read | Vector-upper overread rows | Vector-upper read calls | Prefetch ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| `source_aware_verify` | 3/3 | 3/3 | 1.970 | 28.0 | 29.33 | 10.33 | 14.67 | 0.013 |
| `source_aware_verify_tail_vector_upper` | 3/3 | 3/3 | 1.826 | 28.0 | 19.00 | 0.00 | 19.00 | 0.016 |

Artifacts:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260506-scidocs-source-aware.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260506-scidocs-tail-vector-upper.json`

## Interpretation

The guarded hot path is correct on the medium pressure set and removes legacy
range overread. The tradeoff is visible: this first version reads direct rows
one by one, so read-call count can increase even when row and payload work
decrease. That is acceptable for an opt-in diagnostic scheduler, but not yet a
default production path.

## Batched Direct-Row Follow-up

A follow-up changed the BM25VU2 reader from one read per row to one read per
contiguous row run.

Artifact:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-batched.json`

SciDocs10k q5/q11/q14 stayed exact and full-oracle exact. Structural read
metrics improved only slightly on this set because the threatened tail rows are
almost entirely sparse:

| Path | Vector-upper rows read | Vector-upper overread rows | Vector-upper read calls |
| --- | ---: | ---: | ---: |
| Direct-row BM25VU2 | 19.00 | 0.00 | 19.00 |
| Batched BM25VU2 row runs | 19.00 | 0.00 | 18.67 |

The latency number from this follow-up is not comparable because the run was
load-gated on a busy local machine. The useful conclusion is that simple
contiguous-run batching is correct but not enough for sparse BM25 tails. The
next production path should move to an offset/gather layout, or change physical
row order so threatened BM25 tails become more contiguous.

## Bounded-Span Follow-up

The next follow-up allows small guarded span reads over BM25VU2 rows. This
trades a little overread for fewer read calls while preserving the payload guard
against the legacy code/error range reader.

Artifact:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-bounded-span.json`

SciDocs10k q5/q11/q14 stayed exact and full-oracle exact:

| Path | Vector-upper rows read | Vector-upper overread rows | Vector-upper read calls |
| --- | ---: | ---: | ---: |
| Legacy code/error range reads | 29.33 | 10.33 | 14.67 |
| Direct-row BM25VU2 | 19.00 | 0.00 | 19.00 |
| Contiguous-run BM25VU2 | 19.00 | 0.00 | 18.67 |
| Bounded-span BM25VU2 | 22.00 | 3.00 | 16.33 |

This is the best version of the current BM25VU2 row format so far: it keeps
payload work below the legacy path and recovers part of the read-call gap.
It still does not beat legacy read-call count, so the next real optimization is
a gather-oriented section or a physical layout that clusters likely BM25 tail
proof rows more tightly.

## Page-Gather Follow-up

The next reader keeps the same `BM25VU2` dense row format but changes the C hot
path from range-copy spans to page-local gather reads. Requested sparse rows
that live on the same payload page are decoded under one buffer lock without
copying intervening row records. The guard compares against the legacy physical
read shape because the legacy code/error reader performs two physical reads per
logical row span.

Artifact:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-page-gather.json`

SciDocs10k q5/q11/q14 stayed exact and full-oracle exact:

| Path | Vector-upper rows read | Vector-upper overread rows | Vector-upper read/page calls |
| --- | ---: | ---: | ---: |
| Legacy code/error range reads | 29.33 | 10.33 | 14.67 logical spans |
| Direct-row BM25VU2 | 19.00 | 0.00 | 19.00 row reads |
| Bounded-span BM25VU2 | 22.00 | 3.00 | 16.33 span reads |
| Page-gather BM25VU2 | 19.00 | 0.00 | 20.33 page reads |

The page-gather reader removes overread and keeps latency in the same band as
the previous direct-row path (`1.821ms` mean on this run). It does not by itself
solve sparse page fanout, so the next structural lever remains a format/layout
change that clusters tail proof rows by the scheduler's access order.

## Scheduler-Order Gather Section

The next physical prototype adds `BM25VU3`, a scheduler-order vector-upper
section. It keeps the `BM25VU2` row payload shape, but stores records in the
query-local BM25 tail access order and adds a dense row-to-slot map. The C
reader page-gathers the small map first, sorts requested rows by physical slot,
then page-gathers clustered vector-upper records. If `BM25VU3` is absent, the
same scheduler falls back to `BM25VU2`, then to the legacy code/error reader.

Artifact:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3.json`

SciDocs10k q5/q11/q14 stayed exact and full-oracle exact:

| Path | Vector-upper rows read | Vector-upper overread rows | Vector-upper read/page calls |
| --- | ---: | ---: | ---: |
| Legacy code/error range reads | 29.33 | 10.33 | 14.67 logical spans |
| Page-gather BM25VU2 | 19.00 | 0.00 | 20.33 page reads |
| Scheduler-order BM25VU3 | 19.00 | 0.00 | 7.00 page reads |

This directly addresses the sparse page fanout bottleneck. The structural
result is strong: physical reads dropped below the legacy span count while
preserving exactness and eliminating overread. The latency number from this run
(`4.763ms`) is not suitable as a final regression datapoint because the local
machine was only able to pass the `load1 <= 30` gate briefly; a stricter
`load1 <= 15` rerun was attempted and intentionally stopped after the machine
stayed busy. The next step is to repeat the same benchmark under lower load and
then decide whether the VU3 row-to-slot map should be compressed or replaced by
a block-local map.

## VU3 Split-Telemetry Repeat

The latest follow-up keeps the same `BM25VU3` layout and appends split
telemetry to the source-union explain output:

- `bm25_bound_vector_upper_prefetch_gather_map_reads`
- `bm25_bound_vector_upper_prefetch_gather_record_reads`

This separates the dense row-to-slot map pages from the clustered vector-upper
record pages while keeping the older combined
`bm25_bound_vector_upper_prefetch_range_reads` metric.

Artifacts:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-repeat1.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-repeat2.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-repeat3.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-repeat-summary.json`

SciDocs10k q5/q11/q14, 5 repeats per query, 3 independent sweeps, load-gated at
`load1 <= 35`:

| Metric | Mean across sweeps | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Exact / full-oracle exact | 3/3 sweeps | 3/3 | 3/3 | 3/3 |
| Mean latency | 1.774ms | 1.801ms | 1.650ms | 1.870ms |
| Vector-upper total page reads | 9.00 | 9.00 | 9.00 | 9.00 |
| VU3 map page reads | 2.00 | 2.00 | 2.00 | 2.00 |
| VU3 record page reads | 7.00 | 7.00 | 7.00 | 7.00 |
| Vector-upper rows read | 19.00 | 19.00 | 19.00 | 19.00 |
| Vector-upper overread rows | 0.00 | 0.00 | 0.00 | 0.00 |
| Vector-upper prefetch time | 0.011ms | 0.010ms | 0.009ms | 0.014ms |

The corrected structural interpretation is that VU3 needs 9 total payload page
touches on this pressure window: 2 pages for the dense map and 7 pages for the
clustered records. That still beats the legacy 14.67 logical spans and the
BM25VU2 page-gather 20.33 page reads while preserving exactness. The next
layout decision should focus on reducing the map overhead with compression or a
block-local map, not on another row-record gather variant.

## VU3 Direct-Slot Map Bypass

The next follow-up changes `BM25VU3` from a pure row-to-slot lookup path into a
direct-slot path for the BM25 tail prefetch case. The scheduler is already
iterating `bm25_order`, and the VU3 physical record order is the same
BM25-tail order, so the prefetch batch can pass the source-order slot directly
to the clustered record gather reader. The row-to-slot map remains present as a
fallback for generic row lookups, but this hot path no longer reads map pages.

The segment format also advances the VU3 metadata version to `2`. The map slot
width is now adaptive (`2`, `4`, or `8` bytes), but records keep the same
canonical offset as the old dense-u64 map layout. This preserves record page
clustering; an intermediate pure slot-width layout that shifted `records_offset`
made the record gather worse and was not promoted.

Artifacts:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-direct-slot-repeat1.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-direct-slot-repeat2.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-direct-slot-repeat3.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-tail-vector-upper-gather-vu3-direct-slot-repeat-summary.json`

SciDocs10k q5/q11/q14, 5 repeats per query, 3 independent sweeps, load-gated at
`load1 <= 35`:

| Metric | Mean across sweeps | Median | Min | Max |
| --- | ---: | ---: | ---: | ---: |
| Exact / full-oracle exact | 3/3 sweeps | 3/3 | 3/3 | 3/3 |
| Mean latency | 2.112ms | 1.869ms | 1.808ms | 2.658ms |
| Vector-upper total page reads | 7.00 | 7.00 | 7.00 | 7.00 |
| VU3 map page reads | 0.00 | 0.00 | 0.00 | 0.00 |
| VU3 record page reads | 7.00 | 7.00 | 7.00 | 7.00 |
| Vector-upper rows read | 19.00 | 19.00 | 19.00 | 19.00 |
| Vector-upper overread rows | 0.00 | 0.00 | 0.00 | 0.00 |
| Vector-upper prefetch time | 0.009ms | 0.010ms | 0.008ms | 0.010ms |

This closes the row-to-slot map cost on the current BM25-tail hot path:
structural payload page reads move from `9.00` to `7.00` while preserving the
same exactness and record-gather shape. The remaining VU3 work should focus on
generic row-lookup fallback cases and larger datasets, not on this BM25-order
prefetch path.

## Expanded Direct-Slot Validation

The expanded validation found one important correctness boundary before it was
promoted further. SciDocs q0-q24 stayed exact with the original VU3 direct-slot
prototype, but Quora q0 immediately exposed a tie-break mismatch: the Python
section writer sorted equal BM25 upper-bound rows by row id, while the C BM25
source comparator sorts equal scores by `doc_id`. The VU3 writer now uses the
same `doc_id` tie-break as the C comparator.

Artifacts after the fix:

- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-q0-q24-pagefill-docid-tie.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-quora-q0-q24-direct-slot-docid-tie.json`
- `docs/performance/data/diagnostics/bm25v-tail-vector-upper-hotpath-20260507-scidocs-source-aware-regression-after-vu3-pagefill.json`

| Dataset / scheduler | Exact | Full-oracle exact | Mean ms | VU3 map pages | VU3 record pages | Rows decoded | Overread rows |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| SciDocs q0-q24 / tail-vector-upper | 25/25 | 25/25 | 1.909 | 0.00 | 7.96 | 23.60 | 4.00 |
| Quora q0-q24 / tail-vector-upper | 25/25 | 25/25 | 1.808 | 0.00 | 9.36 | 29.32 | 10.20 |
| SciDocs q5/q11/q14 / source-aware baseline | 3/3 | 3/3 | 1.924 | 0.00 | 0.00 | 29.33 | 10.33 |

The source-aware baseline row verifies that non-tail schedulers still avoid the
VU3 gather path. The direct-slot path is now correct across a second corpus
with non-row-id document ids.

## Page-Local Opportunistic Fill

The latest C reader opportunistically decodes other complete VU3 records on a
payload page that it already had to read, storing them into the vector-upper
cache without counting them as requested cache misses. This is a conservative
cache-local optimization: it does not change the physical format, does not read
additional pages, and does not alter scoring semantics.

The measured benefit is limited. On SciDocs q0-q24 it reduced record page reads
from roughly `8.00` to `7.96` by helping the rare multi-batch case, while adding
`4.00` overread rows on average. On Quora q0-q24 it preserved exactness but did
not solve record page fanout (`9.36` record pages for `19.12` requested rows).

Conclusion: page-local fill is safe and cheap enough to keep as an auxiliary
cache behavior, but it is not the next major BM25v storage direction. The next
real fanout reduction should be a field/term-aware proof section or compact
proof physical section that stores only likely proof rows, instead of full
BM25-order VU3 records.

## BM25VU4 Query-Active Compact Proof

The next prototype changes the physical section, not just the reader strategy.
An intermediate active-row stream that still stored full VU3-style PQ records
was rejected: it reduced the candidate record set, but each proof row was still
large enough that the sparse BM25-order tail continued to fan out across many
record pages.

`BM25VU4` is the first true compact proof section in this line. It stores only
the query-active BM25 tail proof rows, and each record is a 16-byte tuple:

- `row_id u64`
- `vector_upper f32`
- `flags u32`

The C reader prefers `BM25VU4` when the section is present and the lexical query
mask is complete. It reads the compact proof rows directly into the
vector-upper cache and falls back to VU3, then VU2, then the legacy code/error
reader when the section is absent or invalid.

Artifacts:

- `docs/performance/data/diagnostics/bm25v-active-gather-scidocs-q5-q11-q14.json`
- `docs/performance/data/diagnostics/bm25v-active-gather-scidocs-q0-q24.json`
- `docs/performance/data/diagnostics/bm25v-active-gather-quora-q0-q24.json`

| Dataset / scheduler | Exact | Full-oracle exact | Mean ms | Compact proof pages | Rows decoded | Prefetch ms |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| SciDocs q5/q11/q14 / tail-vector-upper | 3/3 | 3/3 | 1.823 | 1.00 | 19.00 | 0.002 |
| SciDocs q0-q24 / tail-vector-upper | 25/25 | 25/25 | 2.002 | 1.04 | 19.72 | 0.003 |
| Quora q0-q24 / tail-vector-upper | 25/25 | 25/25 | 2.128 | 1.00 | 19.12 | 0.003 |

Compared with the previous VU3 direct-slot validation, the same q0-q24 sweeps
drop record page reads from `7.96` to `1.04` on SciDocs and from `9.36` to
`1.00` on Quora while preserving exactness and full-oracle exactness. This
confirms that row-to-slot mapping was no longer the bottleneck; full
BM25-order record page fanout was.

The important limitation is that this is still a query-local proof prototype.
It proves the physical direction and the reader mechanics, but it is not yet a
production query-independent section. The next production design should turn
this result into a durable field/term-aware proof layout, or a
gather-oriented section whose compact upper-bound payload can be reused across
queries without rebuilding a query-specific proof stream.

The SciDocs latency numbers in this final rerun were load-gated on a busy
development machine and should be treated as secondary. The structural proof is
the stable signal: exactness stayed at `100%`, map reads stayed at `0`, and
record page reads collapsed to about one page per query batch.
