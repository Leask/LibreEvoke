# BM25VP1 Vector Acceleration Report

Generated at: `2026-05-23T02:23:58.642844+00:00`

## Decision

BM25VP1 vector acceleration is complete for the current Source-Union V0
productization phase.

The default BM25v path now has a generation-owned vector source with compressed
PQ candidate order and full-vector exact rerank payload. The q100/q300
Source-Union gates keep exact fused top-k parity while using this BM25VP1
source.

ANN/RabitQ-style candidates remain diagnostic-only. A new 15-dataset q100 guard
confirms the earlier conclusion: VectorChord/rabitq8 is promising as a future
vector-source accelerator, but it is not exact enough and does not reduce the
current V0 candidate materialization enough to enter the default path.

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

## 15-Dataset RabitQ Optimizer Gate

The productization follow-up runs the same idea on the 15-dataset Snowflake
256d q100 fixture with `docs_limit=5000`, `top_k=100`, `lists=256`, and
`candidate_k=100,300`.

Artifact:

- `docs/performance/data/diagnostics/bm25v-rabitq8-ann-15x5k-q100-current.json`

Summary:

| Probes | Candidate k | Mean top-k overlap | Min top-k overlap | Mean nDCG vs exact | Mean oracle misses | Mean union candidates | Mean vector recall | Mean ANN ms |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 64 | 100 | 0.903958 | 0.850200 | 0.996655 | 9.604180 | 168.341 | 0.919324 | 2.357009 |
| 64 | 300 | 0.984497 | 0.906800 | 0.999340 | 1.550291 | 512.038 | 0.835036 | 2.357009 |
| 128 | 100 | 0.915340 | 0.866700 | 0.997522 | 8.465991 | 167.803 | 0.977379 | 3.220259 |
| 128 | 300 | 0.996203 | 0.971400 | 0.999855 | 0.379698 | 509.814 | 0.952331 | 3.220259 |

Decision:

- `candidate_k=100` is too lossy.
- `candidate_k=300, probes=128` is close, but still misses exact top-k rows on
  the q100 matrix. The worst dataset is `nfcorpus` with top-k overlap
  `0.9714` and mean oracle misses `2.86`.
- The candidate count is also worse than the current Source-Union V0 q100 gate:
  about `509.8` candidates versus `332.5`.
- The ANN vector latency is only slightly better than the current BM25VP1
  vector-source path at this 5k window scale, so the quality/candidate tradeoff
  is not favorable for V0.

Conclusion: keep VectorChord/rabitq8 as a diagnostic and future large-index
optimizer candidate. Do not expose it in the product API and do not run q300
for this phase unless a stronger fallback/certification path is added.

## Phase 5 Acceptance

| Requirement | Status |
| --- | --- |
| Store compressed vector codes in BM25VP1 | Done: wrapper gates use `pq_subvectors=16`, `pq_centroids=64`. |
| Keep exact/high-fidelity vector rerank payload | Done: wrapper gates use `full_vector_rerank=true`. |
| Expose vector-source telemetry | Done: q100/q300 artifacts report vector source time, scanned rows, order count, payload pages, and cache counters. |
| Add ANN candidate mode behind exact-rerank boundary | Held as diagnostic: the 15-dataset q100 guard is close but not exact and does not beat current V0 candidate materialization. |
| Validate quality | Done: q100/q300 wrapper overlap remains `1.0`; ANN guard is documented separately. |

## Next Phase

Move to the experimental product/API gate with Source-Union V0 as the default.
VectorChord/rabitq8 remains a future optimizer line that needs a stronger
fallback/certification strategy before it can affect default execution.

Machine-readable summary: `docs/performance/data/diagnostics/bm25v-bm25vp1-vector-acceleration-current.json`
