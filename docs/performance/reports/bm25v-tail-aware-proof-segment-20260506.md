# BM25v Tail-Aware Proof Segment Prototype, 2026-05-06

Branch: `bm25v`

## Purpose

This checkpoint turns the previous `BM25VU1` row-window proof-block estimator
into a concrete immutable segment-format prototype and a standalone C
diagnostic reader.

This is not a scheduler hot path. It proves that the storage contract can be
packed, validated, summarized, and read from C before the next medium
read-work benchmark.

## Implemented Shape

Section magic: `BM25VU1`

Format:

- header: canonical offsets, row count, padded proof row count, block count,
  block rows, and fixed proof row width;
- block records: fixed 32-byte summaries containing block id, row range, max
  lexical upper, and flags;
- proof rows: fixed 16-byte records containing row id, lexical upper, and
  flags;
- padding rows: explicit invalid rows so each proof block is fixed-width;
- projection: direct fixed-offset proof-row reads for requested row ids, with
  block ids reported separately for batching diagnostics;
- section placement: shard-forest section directory, independent of
  `BM25VR2` lexical-row metadata.

The V1 payload intentionally stores compact proof metadata only. It does not
store full vectors, full postings, or query-specific fused scores.

## Files

| File | Role |
| --- | --- |
| `scripts/bm25v_segment_format.py` | Python pack/validate/summary helpers for `BM25VU1`. |
| `scripts/test_bm25v_segment_format.py` | Python roundtrip, malformed-row, and row-window decode tests. |
| `scripts/bm25v_tail_aware_proof_diag.c` | Standalone C diagnostic reader. |
| `scripts/test_bm25v_tail_aware_proof_diag.py` | Python/C parity smoke for summary and row-window projection. |

## Validation

Commands:

```bash
python3 -m py_compile \
  scripts/bm25v_segment_format.py \
  scripts/test_bm25v_segment_format.py \
  scripts/test_bm25v_tail_aware_proof_diag.py

python3 scripts/test_bm25v_segment_format.py
python3 scripts/test_bm25v_tail_aware_proof_diag.py
```

Results:

- `bm25v segment format tests passed`
- `bm25v tail-aware proof C diagnostic tests passed`

The C diagnostic test also corrupts one proof row and verifies that the reader
rejects the segment with `invalid BM25VU1 proof row`.

## Boundary

This checkpoint only validates the physical section and diagnostic reader.

It does not prove that `BM25VU1` improves production query latency. The next
stage must materialize this section from medium pressure artifacts and compare
actual C reader proof reads with the current row-upper proof telemetry under
the same exact/full-oracle guard boundary.
