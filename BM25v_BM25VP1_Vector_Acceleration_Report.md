# BM25VP1 Vector Acceleration Report

Generated at: `2026-05-23T02:23:58.642844+00:00`

## Decision

BM25VP1 vector acceleration is complete for the current Source-Union V0
productization phase.

The default BM25v path now has a generation-owned vector source with compressed
PQ candidate order and full-vector exact rerank payload. The q100/q300 public
wrapper gates keep exact fused top-k parity while using this BM25VP1 source.
ANN/RabitQ-style candidates remain diagnostic-only: the conservative external
guard is close to exact, but it is not exact enough to replace the current
full-rerank truth path as the default.

## Source-Union Wrapper Evidence

The product-shaped wrappers use `BM25VP1` plus `BM25VR2` through
`source_aware_verify`. Final ranking remains exact fused rerank.

| Metric | Value |
| --- | ---: |
| q100 queries | `1342` |
| q100 failures | `0` |
| q100 C/exact set overlap | `1.000000` |
| q100 mean C union candidates | `334.031` |
| q100 mean vector source ms | `3.368` |
| q100 p95 vector source ms | `3.740` |
| q100 mean BM25 source ms | `0.124` |
| q100 mean vector scanned rows | `4898.1` |
| q100 mean vector order count | `400.3` |
| q100 mean payload pages | `4765.2` |
| q300 queries | `3742` |
| q300 failures | `0` |
| q300 C/exact set overlap | `1.000000` |
| q300 mean C union candidates | `336.158` |
| q300 mean vector source ms | `3.498` |
| q300 p95 vector source ms | `4.001` |
| q300 mean BM25 source ms | `0.128` |
| q300 mean vector scanned rows | `4890.4` |
| q300 mean vector order count | `400.1` |
| q300 mean payload pages | `4733.4` |

## BM25VP1 Storage Footprint

The current q100/q300 wrapper profile uses:

| Field | Value |
| --- | ---: |
| Dimensions | `256` |
| PQ subvectors | `16` |
| PQ centroids | `64` |
| PQ code bytes per doc | `16` |
| Full-vector rerank bytes per doc | `1024` |
| Approx vector payload bytes per doc | `1040` |

The compact PQ code is therefore the vector-source ordering payload; the
full-vector payload remains present because exact fused rerank is still the
correctness boundary.

## ANN / RabitQ Guard

The external VectorChord/rabitq8 guard remains useful as the future ANN
candidate boundary, but it is not promoted into the default BM25v executor.

| Guard | Top-100 overlap | nDCG vs exact | Vector candidate recall | Qrels recall@100 | ANN mean ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Snowflake, probes=64, candidate_k=100 | `0.905650` | `0.996490` | `0.868250` | `0.889063` | `1.662` |
| Snowflake, probes=128, candidate_k=300 | `0.997600` | `0.999922` | `0.929717` | `0.897063` | `1.993` |

Interpretation:

- `candidate_k=100` is too lossy for a default exact-rerank path.
- `candidate_k=300` with `probes=128` is close enough to keep as a future ANN
  engineering candidate.
- Neither setting changes the Phase 5 default: BM25VP1 can accelerate candidate
  order, but approximate ANN cannot become scoring truth.

## Phase 5 Acceptance

| Requirement | Status |
| --- | --- |
| Store compressed vector codes in BM25VP1 | Done: wrapper gates use `pq_subvectors=16`, `pq_centroids=64`. |
| Keep exact/high-fidelity vector rerank payload | Done: wrapper gates use `full_vector_rerank=true`. |
| Expose vector-source telemetry | Done: q100/q300 artifacts report vector source time, scanned rows, order count, payload pages, and cache counters. |
| Add ANN candidate mode behind exact-rerank boundary | Held as diagnostic: VectorChord/rabitq8 guard is close but not exact enough for default. |
| Validate quality | Done: q100/q300 wrapper overlap remains `1.0`; ANN guard is documented separately. |

## Next Phase

Move to Phase 6: `BM25VR2` lexical acceleration. The next useful work is
block-max/WAND-style lexical pruning and source-order locality inside the
lexical source, while preserving the current exact Source-Union V0 wrapper
contract.

Machine-readable summary: `docs/performance/data/diagnostics/bm25v-bm25vp1-vector-acceleration-current.json`
