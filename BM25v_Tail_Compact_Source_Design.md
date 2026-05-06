# BM25v Tail-Compact Field/Term Source Design

Status: design candidate

Branch: `bm25v`

## Problem

The existing source-aware scheduler is exact, but remaining SciDocs pressure
queries still spend work proving that a deeper BM25 tail cannot beat the
current fused top-k threshold.

Two existing metadata paths were tested:

- global BM25 source order;
- query-active `BM25VC1` field/term stream.

The global BM25 source order is safe but broad. The query-active stream is
also too broad when used directly: on SciDocs10k q11/q14/q20, forced
`BM25VC1` stream prefetch hits the 4096-row diagnostic cap while the actual
BM25 proof tail is only 20 to 45 rows.

However, actual tail-row telemetry shows a narrower signal. When the scheduler
already knows the threatened tail rows, the compact field/term prototype
reports read-gain on q11 and q20:

| Query | Tail rows | Compact read estimate | Read gain |
| ---: | ---: | ---: | ---: |
| 11 | 45 | 21 | 2.24x |
| 14 | 20 | 0 | 0.00x |
| 20 | 32 | 23 | 1.57x |

This means broad query-label streams are not enough, but a tail-aware compact
layout may reduce the cost of proving BM25 tails.

## Design Principle

The next source must be tail-aware, not only query-label-aware.

The scheduler should first identify a threatened BM25 source window using the
current safe global order. The tail-compact source can then help prove or
materialize that specific window with fewer scattered reads.

It must not replace the global BM25 source order as a correctness certificate
until its bound is proven conservative.

## Proposed Section: `BM25VT1`

`BM25VT1` is a candidate immutable generation section for compact field/term
tail proof support.

It is query-independent and generation-owned.

It should store enough information to map a small BM25 tail window and a query
label set to compact row payload reads:

- field/term label dictionary;
- label-to-tail-block directory;
- compact block descriptors sorted by BM25 row order or by local lexical upper;
- row bitmap inside each compact block;
- optional per-row lexical upper or local BM25 contribution upper;
- payload offsets for vector-upper data or row ids that still need vector
  upper lookup.

The first version should not store query-specific scores. It should only store
query-independent metadata needed to reduce reads and bound checks.

## Current Format Prototype

The Python segment format now defines a first `BM25VT1` section contract.

Current layout:

- section magic: `BM25VT1`;
- version: `1`;
- fixed block row width, currently defaulting to `32` rows and capped at
  `64` rows so row membership fits in a `uint64` bitmap;
- sorted UTF-8 field/term labels;
- one label record per field/term label;
- one compact block reference per label/block pair;
- each compact block reference stores:
  - `block_id`;
  - `row_bitmap`;
  - `lexical_upper_max`, the maximum query-independent lexical contribution
    upper stored for that label inside the block;
  - reserved bytes for naturally aligned Python/C decoding.

The section is stored under the existing shard-forest section directory and
depends on `BM25VR2` lexical-row metadata. The validator enforces canonical
offsets, sorted unique labels, contiguous block-ref ranges, strictly
increasing block ids per label, valid row bitmaps, finite non-negative lexical
upper values, and exact block/row reference counts.

Implemented entry points:

- `pack_tail_compact_metadata(...)`;
- `validate_tail_compact_metadata_blob(...)`;
- `read_tail_compact_metadata_summary_from_blob(...)`;
- shard-forest summary discovery under `tail_compact_metadata`.
- `scripts/bm25v_tail_compact_diag.c`, a small C diagnostic reader that
  validates and summarizes the section from an actual segment file.
- `scripts/test_bm25v_tail_compact_diag.py`, the Python/C parity smoke for the
  diagnostic reader.

The C reader also accepts an optional label CSV and emits the de-duplicated row
projection for those labels. This gives the next exactness harness a concrete
way to compare compact label/block projections against the currently
threatened BM25 tail window.

This phase fixes the immutable on-disk/segment contract and proves that C can
decode and project it without packed structs. It does not yet change the C
scheduler or make `BM25VT1` a production query source.

## Candidate Query Flow

1. Run the current source-aware seed.
2. If the current top-k signature needs a deeper BM25 tail proof, identify the
   threatened BM25 tail window.
3. Ask `BM25VT1` for a compact projection of that specific tail window under
   the current query label set.
4. If the compact projection is smaller than the current scattered row-upper
   path, use it to batch vector-upper reads or row checks.
5. If the projection is missing, too broad, or not conservative, fall back to
   the current global BM25 tail proof.

## Exactness Boundary

`BM25VT1` may be used for:

- batched vector-upper lookup for known tail rows;
- ordering known tail rows by tighter label-local lexical upper;
- reducing scattered row reads during tail proof.

`BM25VT1` must not be used for:

- dropping a BM25 tail row without a conservative upper bound;
- replacing global BM25 order when the source cannot prove order coverage;
- approximate early stop in exact/full-oracle guard runs.

## Acceptance Gate

The first prototype must prove:

- exact/full-oracle exact on SciDocs10k q11/q14/q20;
- no increase in exact score evaluations;
- reduced tail proof read work on q11 and q20;
- no material regression on q14, where compact telemetry currently has no
  read-gain signal;
- no Quora q15/q21/q24 non-interference regression.

The first implementation target is diagnostic, not production default.

## Current Decision

Do not integrate broad `BM25VC1` stream prefetch into the scheduler.

Do not integrate full query-label `BM25VT1` projection into the scheduler
either. The first C projection analyzer shows that full-label projection is
still too broad on SciDocs10k q11/q14/q20, projecting almost the whole corpus
while the actual BM25 tail under proof is only tens of rows.

The reconstructed BM25 prefix-window oracle is still useful: q11, q14, and
q20 all had `1.0` recall of the reconstructed tail-window rows inside the
`BM25VT1` projection. The problem is not missing rows. The problem is that
full-label projection has thousands of extra rows, so it cannot reduce work
unless it is explicitly filtered to the threatened tail window.

The C tail-filtered diagnostic adds the stricter check. It can intersect the
query-label projection with a row filter and count touched label-block refs.
That result is also negative for the current layout: q11 needs `268`
label-block refs for `40` filtered rows, q14 needs `189` refs for `20` rows,
and q20 needs `199` refs for `30` rows. This is not a convincing scheduler
win.

Keep `BM25VT1` diagnostic-only. A future retry should redesign the physical
layout around threatened tail-window row order or per-row compact proofs,
rather than broad field/term label-block refs.

## Next Work

The execution plan is tracked in
`BM25v_Tail_Compact_Automation_Plan.md`.

1. Keep the current diagnostic reader and filtered-projection analyzer as
   evidence for the rejected layout.
2. Do not add a scheduler mode for this `BM25VT1` layout.
3. Revisit only if a new layout can reduce label-block refs on q11/q20 without
   increasing exact score evaluations or changing exact results.
