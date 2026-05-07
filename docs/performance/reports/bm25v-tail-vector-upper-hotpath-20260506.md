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
